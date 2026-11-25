"""Directed dispatch-unit probe with the ACTUAL tracked elementwise descriptor encodings.

Run from ``compiler/`` with ``compiler_library`` on PYTHONPATH.

Uses the same reader (command_ordering.py / hw_cycle_eval.py, sha-pinned in
conv_ordering.json provenance) and the same generic HW as the pinned record,
but with the real CONFIG_LD/CONFIG_ST prelude and real MVIN/MVIN2/MVOUT words
(accumulate bit, full-readout bit, 16-row slots, tails). Output: JSON receipt.
"""
import argparse, hashlib, json, time
from pathlib import Path

import yaml

from merlin.targetgen.rtl.command_ordering import Command, Deriver, Dispatch, _ports, isa_view
from merlin.targetgen.rtl.hw_cycle_eval import CycleModel
from merlin.targetgen.rtl.hw_design import load_design
from backend import isa



def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cmd(t):
    return Command(int(t[0]), int(t[1]) & (2**64 - 1), int(t[2]) & (2**64 - 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hw', type=Path, required=True, help='generic HW of the selected core (record provenance)')
    parser.add_argument('--facts', type=Path, required=True, help='base RTL facts (sha b8ff28ed...)')
    parser.add_argument('--contract', type=Path, required=True, help='target contract declaring dispatch ordering ports')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    HW, FACTS, CONTRACT, out = args.hw, args.facts, args.contract, args.output
    t0 = time.time()
    contract = yaml.safe_load(CONTRACT.read_text())
    dispatch = contract['rtl_extraction']['timing_structure']['dispatch']
    doc = json.loads(FACTS.read_text())
    body = doc.get('facts', doc)
    design = load_design(HW.read_text())
    view = isa_view(contract, body, dispatch)
    harness = Dispatch(CycleModel(design, dispatch['module']), _ports(dispatch))
    deriver = Deriver(harness, view)
    deriver.funct_queue()
    print('loaded', round(time.time() - t0, 1), 's', flush=True)
    dram = 0x80010000
    i8_prelude = tuple(cmd(c) for c in (
        isa.config_ld(16, channel=0, scale=1.0, shrink=True),
        isa.config_ld(16, channel=1, scale=1.0, shrink=True),
        isa.config_st(16, scale=0.3779296875, activation=1)))
    i32_prelude = tuple(cmd(c) for c in (
        isa.config_ld(64, channel=0, shrink=False), isa.config_ld(0, channel=1, shrink=False),
        isa.config_st(64)))

    def seed(row, rows=16, cols=16):
        return cmd(isa.mvin(dram, isa.acc_addr(row), rows=rows, cols=cols, channel=0))

    def acc(row, rows=16, cols=16):
        return cmd(isa.mvin(dram + 4096, isa.acc_addr(row, accumulate=True), rows=rows, cols=cols, channel=1))

    def out_(row, rows=16, cols=16, full=False):
        return cmd(isa.mvout(dram + 8192, isa.acc_addr(row, full=full), rows=rows, cols=cols))

    cases = [
        # (label, older, younger, prelude, required)
        ('seed->readout same slot', seed(32), out_(32), i8_prelude, {'completion'}),
        ('accumulate->readout same slot', acc(32), out_(32), i8_prelude, {'completion'}),
        ('accumulate->readout last row', acc(32), out_(47, rows=1), i8_prelude, {'completion'}),
        ('accumulate->readout first row', acc(32), out_(32, rows=1), i8_prelude, {'completion'}),
        ('accumulate->readout next slot (disjoint)', acc(32), out_(48), i8_prelude, {'issue', 'none'}),
        ('readout->seed same slot', out_(32), seed(32), i8_prelude, {'completion'}),
        ('readout->accumulate same slot', out_(32), acc(32), i8_prelude, {'completion'}),
        ('readout->seed last row', out_(32), seed(47, rows=1), i8_prelude, {'completion'}),
        ('readout->seed next slot (disjoint)', out_(32), seed(48), i8_prelude, {'issue', 'none'}),
        ('seed->readout top slot', seed(1008), out_(1008), i8_prelude, {'completion'}),
        ('readout->seed top slot', out_(1008), seed(1008), i8_prelude, {'completion'}),
        ('tail seed->readout 5x5', seed(16, 5, 5), out_(16, 5, 5), i8_prelude, {'completion'}),
        ('tail accumulate->readout 1x5', acc(16, 1, 5), out_(16, 1, 5), i8_prelude, {'completion'}),
        ('tail readout->seed 1x5', out_(16, 1, 5), seed(16, 1, 5), i8_prelude, {'completion'}),
        ('i32 seed->full readout', seed(64), out_(64, full=True), i32_prelude, {'completion'}),
        ('i32 accumulate->full readout', acc(64), out_(64, full=True), i32_prelude, {'completion'}),
        ('full readout->i32 seed', out_(64, full=True), seed(64), i32_prelude, {'completion'}),
        # Same queue: documents why the seed->accumulate drain is retained.
        ('seed->accumulate same slot (same queue)', seed(32), acc(32), i8_prelude, None),
    ]
    rows = []
    ok = True
    for label, older, younger, prelude, required in cases:
        result = harness.order(older, younger, prelude)
        good = required is None or result in required
        ok &= good
        rows.append(dict(case=label, older=older.__dict__, younger=younger.__dict__, observed=result,
                         required=sorted(required) if required else 'recorded only', passed=good))
        print(label, result, 'ok' if good else 'FAIL', flush=True)
    receipt = dict(schema='gemmini.elementwise_tracked_dispatch_probe.v1', passed=ok, cases=rows,
                   probe_cycles=harness.cycles, seconds=round(time.time() - t0, 1),
                   inputs=dict(core_hw_generic=dict(path=str(HW), sha256=sha(HW)),
                               facts=dict(path=str(FACTS), sha256=sha(FACTS)),
                               contract=dict(path=str(CONTRACT), sha256=sha(CONTRACT))),
                   scope='dispatch unit alone (ReservationStation); memory-path completion is the reported '
                         'completion event; not an FPGA measurement')
    Path(out).write_text(json.dumps(receipt, indent=1) + '\n')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
