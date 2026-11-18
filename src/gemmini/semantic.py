"""Semantic field schemas and terminal conversion for direct command operations.

Dynamic i64 fields retain their caller's range obligations. Structural checking
does not prove those ranges, source arithmetic, or physical completion.
"""

from __future__ import annotations

from xdsl.dialects.builtin import ArrayAttr, IntegerAttr, StringAttr, i64
from xdsl.ir import Operation, SSAValue
from xdsl.utils.exceptions import VerifyException

from gemmini.machine import isa


_CONFIG_EX = (
    "dataflow",
    "activation",
    "a_stride",
    "c_stride",
    "scale_bits",
    "in_shift",
    "relu6_shift",
    "a_transpose",
    "b_transpose",
    "set_only_strides",
)
_CONFIG_LD = ("stride", "channel", "scale_bits", "shrink", "block_stride", "pixel_repeats")
_CONFIG_ST = (
    "stride",
    "scale_bits",
    "activation",
    "pool_stride",
    "pool_size",
    "upad",
    "lpad",
    "pool_out_dim",
    "porows",
    "pocols",
    "orows",
    "ocols",
)
_SCHEMAS = {
    "config_ex": ("gemmini.config_ex", _CONFIG_EX),
    "config_ld": ("gemmini.config_ld", _CONFIG_LD),
    "config_st": ("gemmini.config_st", _CONFIG_ST),
    "mvin": ("gemmini.mvin", ("dram", "addr", "rows", "cols", "channel")),
    "mvin2": ("gemmini.mvin", ("dram", "addr", "rows", "cols")),
    "mvin3": ("gemmini.mvin", ("dram", "addr", "rows", "cols")),
    "mvout": ("gemmini.mvout", ("dram", "addr", "rows", "cols")),
    "preload": ("gemmini.preload", ("weight", "c", "weight_rows", "weight_cols", "c_rows", "c_cols")),
    "compute_preloaded": ("gemmini.compute", ("a", "b", "a_rows", "a_cols", "b_rows", "b_cols")),
    "compute_accumulated": ("gemmini.compute", ("a", "b", "a_rows", "a_cols", "b_rows", "b_cols")),
    "flush": ("gemmini.flush", ("skip",)),
    "fence": ("gemmini.fence", ()),
}
_STATIC_FIELDS = {"channel", "a_transpose", "b_transpose", "set_only_strides", "shrink", "skip"}
_LOCAL_FIELDS = {"addr", "weight", "c", "a", "b"}
# Field-slot bounds of the existing terminal packer, not a second encoder.
_BITS = {
    "dataflow": 1,
    "activation": 2,
    "a_stride": 16,
    "c_stride": 16,
    "in_shift": 32,
    "relu6_shift": 16,
    "a_transpose": 1,
    "b_transpose": 1,
    "set_only_strides": 1,
    "channel": 2,
    "shrink": 1,
    "block_stride": 16,
    "pixel_repeats": 8,
    "scale_bits": 32,
    "pool_stride": 2,
    "pool_size": 2,
    "upad": 2,
    "lpad": 2,
    "pool_out_dim": 8,
    "porows": 8,
    "pocols": 8,
    "orows": 8,
    "ocols": 8,
    "skip": 1,
}


def is_semantic(op):
    return "operand_names" in op.attributes


def _fields(op):
    names = op.attributes.get("operand_names")
    if not isinstance(names, ArrayAttr) or any(not isinstance(name, StringAttr) for name in names.data):
        raise VerifyException(f"{op.name}: semantic operand_names must be a string array")
    keys = tuple(name.data for name in names.data)
    if len(keys) != len(op.operands_) or len(set(keys)) != len(keys):
        raise VerifyException(f"{op.name}: semantic operand names must uniquely match operands")
    fields = dict(zip(keys, op.operands_, strict=True))
    for key, attr in op.attributes.items():
        if key in ("operand_names", "command") or key.startswith(("merlin.", "prov.")):
            continue
        if key in fields or not isinstance(attr, IntegerAttr):
            raise VerifyException(f"{op.name}: contradictory or nonnumeric semantic field {key}")
        fields[key] = op.a(key)
    return fields


def verify_operation(op):
    """Check semantic shape, constant slots/resources and dynamic field types."""
    command = op.attributes.get("command")
    if not isinstance(command, StringAttr) or command.data not in _SCHEMAS:
        raise VerifyException(f"{op.name}: unknown semantic command")
    name = command.data
    operation_name, required = _SCHEMAS[name]
    fields = _fields(op)
    optional = set()
    if (
        op.name != operation_name
        or op.res is not None
        or set(fields) - set(required) - optional
        or not set(required) <= set(fields)
    ):
        raise VerifyException(f"{op.name}: semantic fields differ from its named command schema")
    for key, value in fields.items():
        if isinstance(value, SSAValue):
            if value.type != i64 or key in _STATIC_FIELDS:
                raise VerifyException(f"{op.name}: {key} needs a constant or an admitted dynamic i64 field")
            continue
        if key == "dram":
            raise VerifyException(f"{op.name}: DRAM addresses must be explicit i64 operands")
        bits = _BITS.get(key, 16 if key.endswith(("rows", "cols")) else 32)
        if key == "stride" and name == "config_ld":
            bits = i64.width.data
        if type(value) is not int or not 0 <= value < 1 << bits:
            raise VerifyException(f"{op.name}: constant {key} exceeds its unsigned field slot")
        if key == "channel" and value not in (0, 1, 2):
            raise VerifyException(f"{op.name}: selected load channel is unavailable")
        if key in _LOCAL_FIELDS:
            _verify_local(op, key, value, execute=key in ("weight", "a", "b"))
        if key in ("rows", "weight_rows", "c_rows", "a_rows", "b_rows") and value > isa.DIM:
            raise VerifyException(f"{op.name}: {key} exceeds mesh rows")
        if key in ("cols", "weight_cols", "c_cols", "a_cols", "b_cols"):
            maximum = isa.DIM
            local = fields.get("addr")
            if name.startswith("mvin") and type(local) is int and not local & isa.ACC_SELECT:
                maximum *= 4
            if name == "mvout" and type(local) is int and local & isa.ACC_SELECT and not local & isa.ACC_FULL:
                maximum *= 4
            # A dynamic address carries a separate placement/range obligation.
            if isinstance(local, SSAValue) and name in ("mvin", "mvin2", "mvin3", "mvout"):
                maximum *= 4
            if value > maximum:
                raise VerifyException(f"{op.name}: {key} exceeds the command's static mesh extent")


def _verify_local(op, key, value, *, execute):
    if value == isa.GARBAGE:
        return
    if value & isa.ACC_SELECT:
        row = value & (isa.ACC_FULL - 1)
        if row >= isa.ACC_ROWS:
            raise VerifyException(f"{op.name}: {key} exceeds accumulator memory")
        if execute and value & isa.ACC_FULL:
            raise VerifyException(f"{op.name}: {key} requests unsupported full-width accumulator execute input")
    elif value >= isa.SP_ROWS:
        raise VerifyException(f"{op.name}: {key} exceeds scratchpad memory")


def build_operation(command, word_callback):
    from gemmini import dialect

    if command.name not in _SCHEMAS:
        raise ValueError(f"unknown semantic command {command.name!r}")
    operation_name, _ = _SCHEMAS[command.name]
    op_type = next(cls for cls in dialect.GEMMINI_OPS if cls.name == operation_name)
    attributes = {"command": StringAttr(command.name)}
    operands, names = [], []
    for key, value in command.fields:
        if isinstance(value, Operation):
            value = SSAValue.get(value)
        if key == "dram" or isinstance(value, SSAValue):
            operands.append(SSAValue.get(word_callback(value)))
            names.append(StringAttr(key))
        elif type(value) in (int, bool):
            attributes[key] = IntegerAttr(int(value), i64)
        else:
            raise ValueError(f"unsupported semantic value for {key}")
    attributes["operand_names"] = ArrayAttr(names)
    op = op_type(operands=[operands], attributes=attributes)
    verify_operation(op)
    return op
