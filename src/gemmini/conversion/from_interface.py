"""Lower canonical Merlin Interface IR to the existing typed Gemmini strategies.

Merlin owns source recognition and complete program coverage. This target pass
admits one exact Interface matmul/commit function, selects its target schedule,
and materializes its dense pointer ABI. It does not match upstream linalg.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace

from xdsl.context import Context
from xdsl.dialects import arith, func, llvm
from xdsl.dialects.builtin import DictionaryAttr, ModuleOp, NoneAttr, StringAttr, TensorType, i32
from xdsl.passes import ModulePass

from merlin.compiler.dialects import interface
from merlin.compiler.ir.interface_contract import BOUNDARY_ATTRIBUTE as SOURCE_BOUNDARY_ATTRIBUTE
from merlin.compiler.ir.interface_contract import NUMERICAL_ATTRIBUTE, validate_interface
from merlin.compiler.lower.quant.requantization import IntegerGemm
from gemmini.conversion.readout import ReadoutPlan, admit_readout


class InterfaceConversionError(ValueError):
    """The canonical function is outside this implemented Gemmini target route."""


BOUNDARY_ATTRIBUTE = "gemmini.source_boundary"


def _tensor(value, dtype):
    tensor = value.type
    if (
        not isinstance(tensor, TensorType)
        or not isinstance(tensor.encoding, NoneAttr)
        or str(tensor.element_type) != dtype
        or any(dimension <= 0 for dimension in tensor.get_shape())
    ):
        raise InterfaceConversionError(f"target input requires ordinary static dense {dtype} tensors")
    return tuple(tensor.get_shape())


def _dimensions(matmul, commit):
    lhs, rhs = _tensor(matmul.lhs, "i8"), _tensor(matmul.rhs, "i8")
    if commit.output_dtype is None or commit.output_dtype.data not in ("i32", "i8"):
        raise InterfaceConversionError("target commit supports only raw i32 or exact saturated i8 readout")
    result = _tensor(commit.out, commit.output_dtype.data)
    if len(lhs) == len(rhs) == len(result) == 2:
        m, k = lhs
        other_k, n = rhs
        expected = (m, n)
        batch = 1
    elif len(lhs) == len(rhs) == len(result) == 3:
        batch, m, k = lhs
        other_batch, other_k, n = rhs
        expected = (batch, m, n)
        if batch != other_batch:
            raise InterfaceConversionError("batched target input requires equal explicit batch dimensions")
    else:
        raise InterfaceConversionError("target matmul requires rank-two or equal-batch rank-three tensors")
    accumulator = matmul.acc.type.element
    if k != other_k or result != expected or accumulator != TensorType(i32, expected):
        raise InterfaceConversionError("target matmul/commit dimensions or accumulator representation disagree")
    numerical = matmul.attributes.get(NUMERICAL_ATTRIBUTE)
    expected_numerical = {
        "lhs_signedness": "signed",
        "rhs_signedness": "signed",
        "accumulator_initialization": "zero",
        "accumulator_overflow": "wrap",
        "layout": "dense_row_major",
        "contraction": "matmul" if len(lhs) == 2 else "batch_matmul",
    }
    if not isinstance(numerical, DictionaryAttr) or numerical.data != {
        key: StringAttr(value) for key, value in expected_numerical.items()
    }:
        raise InterfaceConversionError("target matmul needs explicit signed i8, zero, wrapping i32 dense semantics")
    return IntegerGemm(batch, m, n, k), expected_numerical


def _entry(module, function):
    validate_interface(module, function=function)
    roots = list(module.body.block.ops)
    if len(roots) != 1 or not isinstance(roots[0], func.FuncOp):
        raise InterfaceConversionError("target conversion requires exactly one complete Interface function")
    entry = roots[0]
    if len(entry.body.blocks) != 1 or len(entry.body.block.args) != 2 or len(entry.function_type.outputs.data) != 1:
        raise InterfaceConversionError("target entry needs one block, two tensor arguments and one tensor result")
    visibility = entry.properties.get("sym_visibility")
    if visibility is not None and visibility.data != "public":
        raise InterfaceConversionError("target pointer entry requires a public source symbol")
    for key in ("arg_attrs", "res_attrs"):
        attributes = entry.properties.get(key)
        if attributes is not None and any(attribute.data for attribute in attributes.data):
            raise InterfaceConversionError(f"target pointer ABI has no mapping for nonempty {key}")
    operations = list(entry.body.block.ops)
    computation = [operation for operation in operations if not isinstance(operation, arith.ConstantOp)]
    if len(computation) != 3:
        raise InterfaceConversionError("target route requires one complete matmul/commit/return computation")
    matmul, commit, returned = computation
    if (
        not isinstance(matmul, interface.MatmulOp)
        or not isinstance(commit, interface.CommitOp)
        or not isinstance(returned, func.ReturnOp)
    ):
        raise InterfaceConversionError("target route accepts canonical Interface matmul/commit only")
    parameters = tuple(commit.readout_params)
    constants = {value.owner for value in parameters}
    if (
        any(not isinstance(owner, arith.ConstantOp) or owner.parent is not entry.body.block for owner in constants)
        or set(operations) != {matmul, commit, returned, *constants}
        or any(use.operation is not commit for value in parameters for use in value.uses)
    ):
        raise InterfaceConversionError(
            "target readout must consume every immutable parameter constant without hidden work"
        )
    if {matmul.lhs, matmul.rhs} != set(entry.body.block.args):
        raise InterfaceConversionError("both target input arguments must be the exact matmul operands")
    if commit.acc is not matmul.acc or tuple(returned.operands) != (commit.out,):
        raise InterfaceConversionError("target route must return the complete committed accumulator")
    if set(commit.properties) - {"epilogue", "output_dtype", "readout"} or matmul.properties:
        raise InterfaceConversionError("target route has unhandled commit or matmul properties")
    dimensions, numerical = _dimensions(matmul, commit)
    readout = admit_readout(commit, dimensions)
    return entry, matmul, commit, dimensions, numerical, readout


@dataclass(frozen=True)
class AdmittedInterface:
    """Target legality and shape choice, before device IR is materialized."""

    entry: func.FuncOp
    matmul: interface.MatmulOp
    commit: interface.CommitOp
    dimensions: IntegerGemm
    numerical: dict
    shape: object
    readout: ReadoutPlan

    @property
    def readout_proof(self):
        return self.readout.proof


def admit_interface(module: ModuleOp, *, function: str | None = None) -> AdmittedInterface:
    """Validate semantics, exact readout and target resources without building IR."""
    from gemmini.lower.primitive.dense.selection import choose_shape

    entry, matmul, commit, dimensions, numerical, readout = _entry(module, function)
    if len(matmul.lhs.type.get_shape()) == 3 and (readout.integer_bias is not None or readout.per_channel):
        raise InterfaceConversionError(
            "parameterized bias/per-channel strategy currently implements rank-two matmul only"
        )
    shape = replace(choose_shape(dimensions), **readout.shape_options())
    shape.validate()
    return AdmittedInterface(entry, matmul, commit, dimensions, numerical, shape, readout)


def _column_target(admitted):
    """Reuse the existing compact lane-zero producer and per-column readout."""
    from gemmini.emit.context import EmissionContext
    from gemmini.lower.dense.base import lower_dense

    d, plan = admitted.dimensions, admitted.readout
    tensors = {
        "lhs": {"shape": [d.m, d.k], "dtype": "i8", "role": "input"},
        "rhs": {"shape": [d.k, d.n], "dtype": "i8", "role": "input"},
        "output": {"shape": [d.m, d.n], "dtype": "i8", "role": "output"},
    }
    arguments = [
        {"tensor": "lhs", "access": "read"},
        {"tensor": "rhs", "access": "read"},
        {"tensor": "output", "access": "write"},
    ]
    attributes = {
        "output_dtype": "i8",
        "acc_scale_by_column": list(plan.scales),
        "relu": plan.relu,
        "epilogue": ["acc_scale"] + (["relu"] if plan.relu else []),
        "dense_pipeline": "compact",
        "dense_column_readout": "recompute",
        "dense_uniform_column_panels": "off",
        "dense_ready_readout": "off",
    }
    if plan.integer_bias is not None:
        tensors["bias"] = {"shape": [d.n], "dtype": "i32", "role": "input"}
        arguments.append({"tensor": "bias", "access": "read"})
        attributes["bias"] = "bias"
        attributes["epilogue"].insert(0, "bias_add")
    context = EmissionContext(
        {
            "tensors": tensors,
            "commands": [],
            "kernel_abi": {"kind": "whole_program", "args": arguments, "outputs": ["output"]},
            "params": {"frontend_entry_bindings": ["lhs", "rhs"]},
        },
        symbol="gemmini_interface_columns",
    )
    schedule = lower_dense(context, "lhs", "rhs", "output", m=d.m, k=d.k, n=d.n, attributes=attributes)
    result = context.finish_target()
    if context.globals:
        raise InterfaceConversionError("selected column strategy introduced unadmitted hidden storage")
    result.attributes["gemmini.interface_column_schedule"] = StringAttr(
        json.dumps(schedule, sort_keys=True, allow_nan=False)
    )
    return result


def convert_interface(module: ModuleOp, *, function: str | None = None) -> ModuleOp:
    """Return typed target IR, retaining the original symbol and argument order.

    Inputs remain in the original function argument order. The caller-owned
    output pointer is appended. All buffers must be dense and disjoint; this
    pass neither allocates host storage nor establishes hardware qualification.
    """
    admitted = admit_interface(module, function=function)
    entry, matmul, commit = admitted.entry, admitted.matmul, admitted.commit
    dimensions, numerical = admitted.dimensions, admitted.numerical
    shape, readout_proof = admitted.shape, admitted.readout_proof
    from gemmini.lower.primitive.dense.batched import build as build_batched
    from gemmini.lower.primitive.dense.kernel import GoldenGemm

    converted = (
        _column_target(admitted)
        if admitted.readout.per_channel
        else build_batched(dimensions.batch, shape)
        if len(matmul.lhs.type.get_shape()) == 3
        else GoldenGemm(shape).build()
    )
    functions = [operation for operation in converted.body.block.ops if isinstance(operation, llvm.FuncOp)]
    if len(functions) != 1:
        raise InterfaceConversionError("selected target strategy did not produce one complete callable kernel")
    target = functions[0]
    target.properties["sym_name"] = entry.sym_name
    target.attributes.update(entry.attributes)
    target.location = entry.location
    target_args = target.body.blocks.first.args
    source_args = entry.body.block.args
    if len(target_args) != (4 if admitted.readout.integer_bias is not None else 3):
        raise InterfaceConversionError("selected target strategy changed the required data and parameter pointer ABI")
    mapping = {
        target_args[0]: target_args[source_args.index(matmul.lhs)],
        target_args[1]: target_args[source_args.index(matmul.rhs)],
    }
    for operation in target.walk():
        operation.operands = tuple(mapping.get(value, value) for value in operation.operands)
    provenance = [
        {
            "operation_ordinal": ordinal,
            "operation": operation.name,
            "attributes": {key: str(value) for key, value in operation.attributes.items()},
        }
        for ordinal, operation in enumerate(module.walk())
        if operation.attributes
    ]
    original = module.attributes.get(SOURCE_BOUNDARY_ATTRIBUTE)
    source_boundary = json.loads(original.data) if isinstance(original, StringAttr) else None
    from merlin.compiler.ir.interface_contract import interface_text

    interface_sha256 = hashlib.sha256(interface_text(module).encode("utf-8")).hexdigest()
    boundary = {
        "schema": "gemmini.interface_function.v1",
        "canonical_interface_sha256": interface_sha256,
        "canonical_source_sha256": source_boundary.get("canonical_source_sha256") if source_boundary else None,
        "source_symbol": entry.sym_name.data,
        "source_signature": str(entry.function_type),
        "source_function_properties": {key: str(value) for key, value in entry.properties.items()},
        "entry_symbol": entry.sym_name.data,
        "pointer_abi": {
            "calling_convention": "C",
            "result": "void",
            "arguments": [
                {
                    "pointer_index": index,
                    "source_argument": index,
                    "role": "lhs" if argument is matmul.lhs else "rhs",
                    "tensor_type": str(argument.type),
                    "access": "read",
                }
                for index, argument in enumerate(source_args)
            ]
            + [
                {
                    "pointer_index": 2,
                    "source_result": 0,
                    "role": "output",
                    "tensor_type": str(commit.out.type),
                    "access": "write",
                }
            ],
            "constant_arguments": (
                [
                    {
                        "pointer_index": 3,
                        "dtype": "i32",
                        "shape": [dimensions.n],
                        "values": list(admitted.readout.integer_bias),
                        "source": f"target-synthesized from canonical f32 bias parameter {admitted.readout.bias_parameter}",
                        "proof": "readout_proof",
                    }
                ]
                if admitted.readout.integer_bias is not None
                else []
            ),
            "constant_bytes": dimensions.n * 4 if admitted.readout.integer_bias is not None else 0,
            "layout": "dense row-major",
            "output_initialization": "exact zero accumulation; separately proven equivalent i32 bias preload when present",
            "required_buffer_relation": "input and output storage are disjoint",
            "allocation_and_lifetime": "caller-owned",
        },
        "dimensions": asdict(dimensions),
        "schedule": (
            {
                "route": "compact-column-recompute",
                "receipt": json.loads(converted.attributes["gemmini.interface_column_schedule"].data),
            }
            if admitted.readout.per_channel
            else asdict(shape)
        ),
        "numerical_contract": numerical,
        "readout_proof": readout_proof,
        "source_boundary": source_boundary,
        "provenance": provenance,
        "coverage": "complete single Interface function",
        "execution": "not_run",
        "qualification": "not_established",
    }
    converted.attributes.update(module.attributes)
    converted.attributes[BOUNDARY_ATTRIBUTE] = StringAttr(json.dumps(boundary, sort_keys=True, allow_nan=False))
    converted.location = module.location
    converted.verify()
    return converted


def _replace_module(original, converted):
    for operation in reversed(list(original.body.block.ops)):
        original.body.block.detach_op(operation)
        operation.erase()
    for operation in list(converted.body.block.ops):
        converted.body.block.detach_op(operation)
        original.body.block.add_op(operation)
    original.attributes.clear()
    original.attributes.update(converted.attributes)


@dataclass(frozen=True)
class FromInterfacePass(ModulePass):
    """Materialize one admitted canonical Interface function as typed Gemmini IR."""

    name = "gemmini-from-interface"
    function: str | None = None

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        _replace_module(op, convert_interface(op, function=self.function))
