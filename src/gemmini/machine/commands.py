"""Unpacked semantic accelerator commands; register encoding belongs to conversion."""

from __future__ import annotations

from dataclasses import dataclass
from gemmini.machine import isa

DIM = isa.DIM
GARBAGE = isa.GARBAGE


@dataclass(frozen=True)
class Command:
    name: str
    fields: tuple[tuple[str, object], ...]

    def __post_init__(self):
        if (
            type(self.name) is not str
            or type(self.fields) is not tuple
            or any(type(row) is not tuple or len(row) != 2 or type(row[0]) is not str for row in self.fields)
            or len(dict(self.fields)) != len(self.fields)
        ):
            raise ValueError("semantic commands need an immutable named field tuple")

    @property
    def funct(self):
        """Original command metadata only; this does not pack register operands."""
        if self.name == "fence":
            return None
        if self.name.startswith("config_"):
            return isa.FUNCT["config"]
        if self.name == "mvin":
            channel = dict(self.fields).get("channel", 0)
            if not isinstance(channel, int) or channel not in (0, 1, 2):
                raise ValueError("load channel must be a selected constant")
            return isa.FUNCT[("mvin", "mvin2", "mvin3")[channel]]
        try:
            return isa.FUNCT[self.name]
        except KeyError:
            raise ValueError(f"unknown semantic command {self.name!r}") from None

    def to_operation(self, word_callback):
        from gemmini.semantic import build_operation

        return build_operation(self, word_callback)


def _command(name, fields):
    if name in ("mvin2", "mvin3"):
        fields = dict(fields)
        fields["channel"] = ("mvin", "mvin2", "mvin3").index(name)
        name = "mvin"
    if name.startswith("config_"):
        fields = dict(fields)
        scale = fields.pop("scale")
        if fields.get("scale_bits") is None:
            fields["scale_bits"] = isa.f32_bits(scale)
    return Command(name, tuple((key, value) for key, value in fields.items() if key != "fb" and value is not None))


def config_ex(
    dataflow=1,
    activation=0,
    a_stride=1,
    c_stride=1,
    scale=1.0,
    in_shift=0,
    relu6_shift=0,
    a_transpose=False,
    b_transpose=False,
    set_only_strides=False,
    scale_bits=None,
    fb=None,
):
    return _command("config_ex", locals())


def config_ld(stride, channel=0, scale=1.0, shrink=False, block_stride=DIM, pixel_repeats=1, scale_bits=None, fb=None):
    return _command("config_ld", locals())


def config_st(
    stride,
    scale=1.0,
    activation=0,
    pool_stride=0,
    pool_size=0,
    upad=0,
    lpad=0,
    pool_out_dim=0,
    porows=0,
    pocols=0,
    orows=0,
    ocols=0,
    scale_bits=None,
    fb=None,
):
    return _command("config_st", locals())


def mvin(dram, addr, rows=DIM, cols=DIM, channel=0, fb=None):
    return _command("mvin", locals())


def mvin2(dram, addr, rows=DIM, cols=DIM, fb=None):
    return _command("mvin2", locals())


def mvin3(dram, addr, rows=DIM, cols=DIM, fb=None):
    return _command("mvin3", locals())


def mvout(dram, addr, rows=DIM, cols=DIM, fb=None):
    return _command("mvout", locals())


def preload(weight, c, weight_rows=DIM, weight_cols=DIM, c_rows=DIM, c_cols=DIM, fb=None):
    return _command("preload", locals())


def compute_preloaded(a, b=GARBAGE, a_rows=DIM, a_cols=DIM, b_rows=DIM, b_cols=DIM, fb=None):
    return _command("compute_preloaded", locals())


def compute_accumulated(a, b=GARBAGE, a_rows=DIM, a_cols=DIM, b_rows=DIM, b_cols=DIM, fb=None):
    return _command("compute_accumulated", locals())


def flush(skip=0):
    return _command("flush", locals())


def fence(ctx=None):
    """Return the semantic synchronization op; selected conversion retains its fence."""
    return Command("fence", ())


config_mvin = config_ld
config_mvout = config_st
compute_accumulate = compute_accumulated
