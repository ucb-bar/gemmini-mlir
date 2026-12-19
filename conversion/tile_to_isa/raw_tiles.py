"""Schedule raw Gemmini tiles with optional scratchpad weight residency."""

from io import StringIO

from xdsl.context import Context
from xdsl.dialects import builtin, func
from xdsl.parser import Parser
from xdsl.printer import Printer

IDENTITY_SCALE = 0x3F800000
FENCE = '    "gemmini_host.fence"() : () -> ()'


def command(catalog, name, *, buffer=None, **fields):
    descriptor = catalog["operations"][name]
    if descriptor.get("compiler_use", {}).get("policy") == "forbidden":
        raise ValueError(f"{name} is forbidden by the selected ISA")
    values = {key: bounds[0] for key, bounds in descriptor["attributes"].items()}
    fields = {"word_xs1": 1, "word_xs2": 1, **fields}
    if fields.keys() - values.keys():
        raise ValueError(f"unknown Gemmini ISA fields for {name}")
    values.update(fields)
    attrs = [f"{key} = {value} : ui64" for key, value in values.items()]
    if buffer is not None:
        attrs.append(f"host_buffer = {buffer} : i64")
    return f'    "gemmini_isa.{name}"() {{{", ".join(attrs)}}} : () -> ()'


def schedule(catalog, dim, controls, lhs, rhs, output, retain_weight):
    def emit(name, **fields):
        return command(catalog, name, **fields)

    yield emit("mvin", buffer=lhs, rs2_destination_row=0,
               rs2_destination_columns=dim, rs2_destination_rows=dim)
    if not retain_weight:
        yield emit("mvin", buffer=rhs, rs2_destination_row=dim,
                   rs2_destination_columns=dim, rs2_destination_rows=dim)
    yield emit("preload", rs1_preload_row=dim, rs1_preload_columns=dim, rs1_preload_rows=dim,
               rs2_destination_columns=dim, rs2_destination_rows=dim, **controls["load_weights"])
    yield emit("compute_preloaded", rs1_a_columns=dim, rs1_a_rows=dim,
               rs2_b_columns=dim, rs2_b_rows=dim, **controls["first_product"])
    yield emit("mvout", buffer=output, rs2_source_columns=dim, rs2_source_rows=dim, **controls["readout"])


def convert(text: str, *, tile, catalog, dim, controls) -> str:
    ctx = Context()
    for dialect in (builtin.Builtin, func.Func, tile):
        ctx.load_dialect(dialect)
    module = Parser(ctx, text).parse_module()
    module.verify()
    unit = builtin.DictionaryAttr({"gemmini": builtin.StringAttr(catalog["design_sha256"])})
    functions = tuple(module.body.block.ops)
    if (module.attributes.get("merlin.units", module.attributes.get("merlin_iface.units")) != unit or not functions
            or any(not isinstance(function, func.FuncOp) or len(function.body.blocks) != 1 for function in functions)):
        raise ValueError("the native Gemmini stage requires pinned single-block device functions")
    reuse = module.attributes.get("merlin.tile_reuse", module.attributes.get("merlin_iface.tile_reuse",
                                                                            builtin.ArrayAttr([])))
    if reuse and (len(functions) != 1 or functions[0].sym_name.data != "forward"):
        raise ValueError("residency requires the original single device entry")
    bodies = [_lower_function(function, catalog, dim, controls, reuse) for function in functions]
    return "\n".join(("builtin.module {", *bodies, "}")) + "\n"


def _lower_function(function, catalog, dim, controls, reuse):
    block = function.body.block
    operations = list(block.ops)
    end = operations.pop()
    if not isinstance(end, func.ReturnOp) or not operations or any(op.name != "gemmini_tile.matmul" for op in operations):
        raise ValueError("the native Gemmini stage requires raw tiles followed by func.return")
    inputs = {value: index for index, value in enumerate(block.args)}
    outputs = {value: len(inputs) + index for index, value in enumerate(end.operands)}
    if ({value for op in operations for value in op.operands} != inputs.keys()
            or {op.results[0] for op in operations} != outputs.keys() or len(outputs) != len(end.operands)):
        raise ValueError("raw Gemmini tiles take function arguments and return each result exactly once")

    retain = set()
    for request in reuse:
        row = request.data
        producer, consumer = (row[key].value.data for key in ("producer", "consumer"))
        if (row["kind"].data != "retain_weight" or row["unit"].data != "gemmini" or row["mapping"].data != "matmul"
                or not 0 <= producer < consumer < len(operations) or consumer != producer + 1 or consumer in retain
                or operations[producer].operands[1] is not operations[consumer].operands[1]):
            raise ValueError("Gemmini weight residency requires consecutive tiles using the same RHS")
        retain.add(consumer)

    abi = ", ".join(f"%p{i}: !llvm.ptr" for i in range(len(inputs) + len(outputs)))
    name = StringIO()
    Printer(stream=name).print_symbol_name(function.sym_name.data)
    lines = [f"  func.func {name.getvalue()}({abi}) {{", command(catalog, "flush"),
             command(catalog, "config_execute", rs1_dataflow=1, rs1_a_stride=1,
                     rs1_accumulator_scale_bits=IDENTITY_SCALE, rs2_c_stride=1),
             command(catalog, "config_load", rs1_pixel_repeats=1, rs1_block_stride=dim,
                     rs1_scale_bits=IDENTITY_SCALE, rs2_host_stride_bytes=dim),
             command(catalog, "config_store", rs2_host_stride_bytes=4 * dim, rs2_accumulator_scale_bits=IDENTITY_SCALE)]
    for index, op in enumerate(operations):
        lhs, rhs = (inputs[value] for value in op.operands)
        lines.extend(schedule(catalog, dim, controls, lhs, rhs, outputs[op.results[0]], index in retain))
        lines.append(FENCE)
    return "\n".join((*lines, "    func.return", "  }"))
