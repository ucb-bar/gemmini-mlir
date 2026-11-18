"""Wrap a complete Interface-derived native kernel without claiming completion.

The wrapper and its proposed ABI are target artifacts. Merlin's original
platform validator must admit completion and CPU visibility before C dispatch
can use them; an object build or the existing fence alone cannot do that.
"""

from __future__ import annotations

import json
import hashlib

from xdsl.dialects import func, llvm
from xdsl.dialects.builtin import StringAttr

from merlin.compiler.backend.interface import CRegionABI, TensorPort
from merlin.compiler.dialects.interface import MatmulOp
from merlin.compiler.ir.interface_contract import interface_text, parse_interface
from merlin.compiler.ir.logical_abi import logical_abi

from gemmini.machine.isa import DATA_ROOT


def _check_ports(source_entry, pointer_abi):
    """Check the proposed native port order against the actual Interface operands."""
    products = [operation for operation in source_entry.body.block.ops if isinstance(operation, MatmulOp)]
    if len(products) != 1 or {products[0].lhs, products[0].rhs} != set(source_entry.body.block.args):
        raise ValueError("Interface target wrapper requires the complete ordered matmul input boundary")
    expected_ports = [
        {
            "pointer_index": index,
            "source_argument": index,
            "role": "lhs" if argument is products[0].lhs else "rhs",
            "tensor_type": str(argument.type),
            "access": "read",
        }
        for index, argument in enumerate(source_entry.body.block.args)
    ] + [
        {
            "pointer_index": 2,
            "source_result": 0,
            "role": "output",
            "tensor_type": str(source_entry.function_type.outputs.data[0]),
            "access": "write",
        }
    ]
    if (
        pointer_abi.get("arguments") != expected_ports
        or pointer_abi.get("calling_convention") != "C"
        or pointer_abi.get("result") != "void"
        or pointer_abi.get("layout") != "dense row-major"
    ):
        raise ValueError("Interface target pointer record differs from the actual source ports and layout")


def _constant_arguments(record, *, columns, symbol, alignment):
    """Bind the declared derived i32 bias table, never an extra runtime input."""
    pointer_abi = record.get("pointer_abi")
    if not isinstance(pointer_abi, dict):
        raise ValueError("Interface target wrapper has no explicit pointer ABI")
    constants = pointer_abi.get("constant_arguments", [])
    if not isinstance(constants, list) or len(constants) > 1:
        raise ValueError("implemented target wrapper supports one immutable bias table")
    if not constants:
        if pointer_abi.get("constant_bytes", 0) != 0:
            raise ValueError("target constant storage is missing its declared pointer binding")
        return [], [], 0
    constant = constants[0]
    fields = {"pointer_index", "dtype", "shape", "values", "source", "proof"}
    if (
        not isinstance(constant, dict)
        or set(constant) != fields
        or type(constant["pointer_index"]) is not int
        or constant["pointer_index"] != 3
        or constant["dtype"] != "i32"
        or constant["shape"] != [columns]
        or not isinstance(constant["values"], list)
        or len(constant["values"]) != columns
        or any(type(value) is not int or not -(1 << 31) <= value < (1 << 31) for value in constant["values"])
        or not isinstance(constant["source"], str)
        or not constant["source"]
        or constant["proof"] != "readout_proof"
        or not isinstance(record.get("readout_proof"), dict)
        or pointer_abi.get("constant_bytes") != columns * 4
    ):
        raise ValueError("derived bias table differs from its exact typed constant argument record")
    proof = record["readout_proof"]
    if (
        proof.get("integer_bias") != constant["values"]
        or proof.get("integer_bias_bytes") != columns * 4
        or type(proof.get("source_bias_parameter")) is not int
        or proof["source_bias_parameter"] < 0
    ):
        raise ValueError("derived bias table differs from the original-channel-order readout proof")
    name = symbol + "_bias"
    values = ", ".join(str(value) for value in constant["values"])
    declaration = f"_Alignas({alignment}) static const int32_t {name}[{columns}] = {{{values}}};\n"
    return [declaration], [name], columns * 4


def prepare_call(target, source):
    """Return a renamed target module, C wrapper and exact proposed pointer ABI."""
    interface = parse_interface(source.text)
    definitions = list(interface.body.block.ops)
    if len(definitions) != 1 or not isinstance(definitions[0], func.FuncOp):
        raise ValueError("Interface wrapper requires one complete tensor function")
    signature = definitions[0].function_type
    inputs = tuple(TensorPort.from_type(typ) for typ in signature.inputs)
    outputs = tuple(TensorPort.from_type(typ) for typ in signature.outputs)
    if len(inputs) != 2 or len(outputs) != 1 or not outputs[0].shape:
        raise ValueError("implemented target wrapper requires two inputs and one output")
    converted = target.clone()
    functions = list(converted.body.block.ops)
    if len(functions) != 1 or not isinstance(functions[0], llvm.FuncOp):
        raise ValueError("Interface target wrapper has module storage or additional callees")
    entry = functions[0]
    # Target loops may contain several LLVM blocks. Only a declaration with no
    # body is excluded before checking the concrete entry signature.
    if not entry.body.blocks:
        raise ValueError("Interface target wrapper requires a defined native function")
    boundary = converted.attributes.get("gemmini.source_boundary")
    if not isinstance(boundary, StringAttr):
        raise ValueError("Interface target wrapper needs the actual source-to-pointer ABI record")
    record = json.loads(boundary.data)
    if (
        not isinstance(record, dict)
        or record.get("entry_symbol") != entry.sym_name.data
        or record.get("source_symbol") != definitions[0].sym_name.data
        or record.get("source_signature") != str(signature)
        or record.get("canonical_interface_sha256")
        != hashlib.sha256(interface_text(interface).encode("utf-8")).hexdigest()
    ):
        raise ValueError("Interface target differs from its exact canonical source or pointer ABI record")
    symbol = "gemmini_region_" + source.sha256[:32]
    device = symbol + "_device"
    pointer_abi = record.get("pointer_abi")
    if not isinstance(pointer_abi, dict):
        raise ValueError("Interface target wrapper has no explicit pointer ABI")
    _check_ports(definitions[0], pointer_abi)
    widths = {"i8": 1, "i16": 2, "f16": 2, "bf16": 2, "i32": 4, "f32": 4, "i64": 8, "f64": 8}
    alignment = max(
        logical_abi(DATA_ROOT / "abi.yaml").alignment_bytes,
        4 if pointer_abi.get("constant_arguments") else 1,
        *(widths[port.dtype] for port in (*inputs, *outputs)),
    )
    constants, constant_arguments, constant_bytes = _constant_arguments(
        record, columns=outputs[0].shape[-1], symbol=symbol, alignment=alignment
    )
    arguments = entry.body.blocks.first.args
    if (
        len(arguments) != 3 + len(constant_arguments)
        or entry.function_type.is_variadic
        or not isinstance(entry.function_type.output, llvm.LLVMVoidType)
        or any(value.type != llvm.LLVMPointerType() for value in arguments)
    ):
        raise ValueError("Interface target wrapper differs from its external and constant pointer ABI")
    if any(operation.name in {"llvm.call", "llvm.alloca", "llvm.mlir.addressof"} for operation in entry.walk()):
        raise ValueError("Interface target wrapper needs unadmitted external calls or extra host storage")
    record.update(wrapped_source_entry=entry.sym_name.data, entry_symbol=device)
    record["wrapper_constant_bytes"] = constant_bytes
    converted.attributes["gemmini.source_boundary"] = StringAttr(json.dumps(record, sort_keys=True, allow_nan=False))
    entry.properties["sym_name"] = StringAttr(device)
    converted.verify()
    # Retain the selected public target ABI's alignment as well as the natural
    # host representation requirement. Neither is inferred from tensor shapes.
    abi = CRegionABI(symbol, inputs, outputs, alignment, ("call.c", "kernel.o"), resource_kind="accelerator")
    pointers = ["inputs[0]", "inputs[1]", "outputs[0]"]
    checks = " || ".join(f"!{value} || ((uintptr_t){value} & {alignment - 1}u)" for value in pointers)
    signature = "const void *, const void *, void *" + ", const void *" * len(constant_arguments)
    call_arguments = [*pointers, *constant_arguments]
    wrapper = (
        "#include <stdint.h>\n" + "".join(constants) + f"extern void {device}({signature});\n"
        f"int {symbol}(void *context, const void *const *inputs, void *const *outputs) {{\n"
        "  (void)context;\n"
        "  if (!inputs || !outputs) return -1;\n"
        f"  if ({checks}) return -1;\n"
        f"  {device}({', '.join(call_arguments)});\n"
        "  return 0;\n"
        "}\n"
    )
    return converted, wrapper, abi
