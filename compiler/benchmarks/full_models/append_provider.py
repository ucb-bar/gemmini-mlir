#!/usr/bin/env python3
"""Append an independently linked RV64 provider without relocating the controller.

Original input is immutable. Patches require explicit original bytes and an
external instruction-boundary/call-target audit. The output keeps the original
entrypoint, numerical checks, data, timers and memory addresses.
"""
import argparse
import hashlib
import json
import shutil
import struct
from pathlib import Path

if not __debug__:
    raise RuntimeError('ELF validation requires Python without -O')

EH = struct.Struct('<16sHHIQQQIHHHHHH')
PH = struct.Struct('<IIQQQQQQ')
SH = struct.Struct('<IIQQQQIIQQ')
SY = struct.Struct('<IBBHQQ')


def pin(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return dict(path=str(path.resolve()), bytes=path.stat().st_size, sha256=digest.hexdigest())


class Elf:
    def __init__(self, path):
        self.path = Path(path)
        with self.path.open('rb') as stream:
            self.header = list(EH.unpack(stream.read(EH.size)))
            h = self.header
            assert h[0][:7] == b'\x7fELF\x02\x01\x01' and h[1:4] == [2, 243, 1], 'requires RV64LE executable'
            assert h[8:10] == [64, 56] and h[11] == 64 and 0 < h[12] < 0xff00
            stream.seek(h[5])
            self.ph = [list(PH.unpack(stream.read(PH.size))) for _ in range(h[10])]
            stream.seek(h[6])
            self.sh = [list(SH.unpack(stream.read(SH.size))) for _ in range(h[12])]
            strings = self.sh[h[13]]
            stream.seek(strings[4])
            self.names = stream.read(strings[5])
        self.loads = [p for p in self.ph if p[0] == 1]
        assert all(p[5] <= p[6] for p in self.loads)

    def read(self, offset, length):
        with self.path.open('rb') as stream:
            stream.seek(offset)
            data = stream.read(length)
        assert len(data) == length
        return data

    def offset(self, address, length=1):
        candidates = [p[2] + address - p[3] for p in self.loads if p[3] <= address and address + length <= p[3] + p[5]]
        assert len(candidates) == 1, (hex(address), length, candidates)
        return candidates[0]

    def section_name(self, section):
        end = self.names.index(0, section[0])
        return self.names[section[0]:end].decode()

    def symbols(self):
        symbols = {}
        for section in self.sh:
            if section[1] != 2:
                continue
            strings = self.sh[section[6]]
            data = self.read(strings[4], strings[5])
            assert section[9] == SY.size
            raw = self.read(section[4], section[5])
            for offset in range(0, len(raw), SY.size):
                name, info, other, index, value, size = SY.unpack_from(raw, offset)
                if name and index:
                    text = data[name:data.index(0, name)].decode()
                    symbols[text] = dict(address=value, size=size, section=index)
        return symbols


def jump(source, target):
    delta = target - source
    high = (delta + 0x800) >> 12
    low = delta - (high << 12)
    assert source % 2 == target % 2 == 0
    assert -(1 << 19) <= high < (1 << 19) and -2048 <= low < 2048, 'AUIPC/JALR target outside signed reach'
    # auipc t0, high20; jalr zero, low12(t0). Preserve return address and arguments.
    return struct.pack('<II', ((high & 0xfffff) << 12) | (5 << 7) | 0x17,
                       ((low & 0xfff) << 20) | (5 << 15) | 0x67)


def append(original, provider, manifest, output):
    original, provider, output = Path(original), Path(provider), Path(output)
    assert not output.exists() and original.resolve() != output.resolve()
    a, b = Elf(original), Elf(provider)
    assert a.header[7] == b.header[7], 'ELF ABI flags differ'
    original_pin, provider_pin = pin(original), pin(provider)
    assert original_pin['sha256'] == manifest['original_sha256']
    assert provider_pin['sha256'] == manifest['provider_sha256']
    regions = [(p[3], p[3] + p[6]) for p in a.loads]
    for region in manifest.get('reserved_intervals', []):
        regions.append(tuple(int(v, 0) if isinstance(v, str) else v for v in region))
    for p in b.loads:
        assert p[6] > 0 and p[7] >= 1 and p[7] & (p[7] - 1) == 0
        start, end = p[3], p[3] + p[6]
        assert all(end <= lo or start >= hi for lo, hi in regions), 'provider overlaps original or reserved memory'
        regions.append((start, end))
    ph_end = a.header[5] + (len(a.ph) + len(b.loads)) * PH.size
    old_ph_end = a.header[5] + len(a.ph) * PH.size
    first_payload = min(p[2] for p in a.loads)
    assert ph_end <= first_payload
    assert a.read(old_ph_end, ph_end - old_ph_end) == bytes(ph_end - old_ph_end), 'no unused program header space'
    symbols = b.symbols()
    patches = []
    for row in manifest['patches']:
        source = int(row['address'], 0)
        expected = bytes.fromhex(row['expected_prefix'])
        assert len(expected) >= 8 and len(expected) % 2 == 0
        offset = a.offset(source, len(expected))
        assert a.read(offset, len(expected)) == expected, 'original prefix mismatch'
        # Require the patch to end on a complete ordinary RVC/RV32 instruction.
        cursor = 0
        while cursor < len(expected):
            half = int.from_bytes(expected[cursor:cursor + 2], 'little')
            assert half & 0x1f != 0x1f, 'unsupported long instruction'
            cursor += 4 if half & 3 == 3 else 2
        assert cursor == len(expected), 'prefix cuts an instruction'
        target = symbols[row['target_symbol']]['address']
        assert any(p[1] & 1 and p[3] <= target < p[3] + p[5] for p in b.loads)
        payload = jump(source, target) + b'\x01\x00' * ((len(expected) - 8) // 2)
        patches.append(dict(address=hex(source), file_offset=offset, target=hex(target),
                            target_symbol=row['target_symbol'], old=expected.hex(), new=payload.hex()))
    assert patches and len({r['address'] for r in patches}) == len(patches)
    intervals = sorted((p['file_offset'], p['file_offset'] + len(bytes.fromhex(p['new']))) for p in patches)
    assert all(left[1] <= right[0] for left, right in zip(intervals, intervals[1:])), 'overlapping patch intervals'
    # Preflight complete. Failures after this point retain a fresh partial output.
    shutil.copyfile(original, output)
    extra_ph, offsets = [], []
    with output.open('r+b') as stream:
        stream.seek(0, 2)
        for p in b.loads:
            alignment = max(4096, p[7])
            position = stream.tell()
            offset = position + ((p[3] - position) % alignment)
            stream.seek(offset)
            stream.write(b.read(p[2], p[5]))
            mapped = list(p)
            mapped[2] = offset
            extra_ph.append(mapped)
            offsets.append((p, offset))
        sections = [list(s) for s in a.sh]
        names = bytearray(a.names)
        for section in b.sh:
            if not section[2] & 2 or not section[5]:
                continue
            mapped = list(section)
            mapped[0] = len(names)
            names.extend(('.provider' + b.section_name(section)).encode() + b'\0')
            if mapped[1] != 8:
                choices = [(p, off) for p, off in offsets if p[3] <= section[3] and section[3] + section[5] <= p[3] + p[5]]
                assert len(choices) == 1, b.section_name(section)
                p, off = choices[0]
                mapped[4] = off + section[3] - p[3]
            mapped[6] = mapped[7] = 0
            sections.append(mapped)
        shstr_index = len(sections)
        shstr_name = len(names)
        names.extend(b'.provider.shstrtab\0')
        stream.seek(0, 2)
        names_offset = stream.tell()
        stream.write(names)
        sections.append([shstr_name, 3, 0, 0, names_offset, len(names), 0, 0, 1, 0])
        table_offset = (stream.tell() + 7) & ~7
        stream.seek(table_offset)
        for section in sections:
            stream.write(SH.pack(*section))
        header = list(a.header)
        header[6], header[10], header[12], header[13] = table_offset, len(a.ph) + len(extra_ph), len(sections), shstr_index
        stream.seek(0)
        stream.write(EH.pack(*header))
        stream.seek(a.header[5])
        for p in a.ph + extra_ph:
            stream.write(PH.pack(*p))
        for patch in patches:
            stream.seek(patch['file_offset'])
            stream.write(bytes.fromhex(patch['new']))
    # Read back the final loader-visible mapping and entry patches.
    final = Elf(output)
    assert final.header[4] == a.header[4] and final.ph == a.ph + extra_ph
    for row in patches:
        assert final.read(row['file_offset'], len(bytes.fromhex(row['new']))) == bytes.fromhex(row['new'])
    # Original loaded payloads may change only in the explicitly recorded jumps.
    for segment in a.loads:
        with original.open('rb') as old, output.open('rb') as new:
            old.seek(segment[2])
            new.seek(segment[2])
            base, remaining = segment[2], segment[5]
            while remaining:
                length = min(8 << 20, remaining)
                x, y = old.read(length), new.read(length)
                assert len(x) == len(y) == length
                if x != y:
                    assert all(any(lo <= base + i < hi for lo, hi in intervals)
                               for i, (left, right) in enumerate(zip(x, y)) if left != right), 'original loaded bytes changed outside entry patches'
                base += length
                remaining -= length
    for old_segment, new_segment in zip(b.loads, extra_ph):
        assert b.read(old_segment[2], old_segment[5]) == final.read(new_segment[2], new_segment[5]), 'appended provider bytes differ'
    assert pin(original) == original_pin and pin(provider) == provider_pin, 'source changed during append'
    return dict(schema='merlin.matched_provider_append.v1', original=original_pin, provider=provider_pin,
                output=pin(output), patches=patches, appended_load_segments=extra_ph,
                original_loaded_payload_preserved_outside_jumps=True, appended_payload_matches_provider=True,
                original_entry_unchanged=hex(a.header[4]), reserved_intervals=manifest.get('reserved_intervals', []),
                numerical_status='not_executed', source_producer=pin(__file__))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    m = json.loads(args.manifest.read_text())
    receipt = append(m['original'], m['provider'], m, args.output)
    args.output.with_suffix('.append.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))
