"""Lower encoded Gemmini commands to the bare-pointer RV64 LLVM ABI."""

from io import StringIO

from xdsl.context import Context
from xdsl.dialects import builtin, func, llvm
from xdsl.parser import Parser
from xdsl.printer import Printer

def convert(text: str, *, machine, catalog) -> str:
    ctx = Context(allow_unregistered=True)
    for dialect in (builtin.Builtin, func.Func, llvm.LLVM, machine):
        ctx.load_dialect(dialect)
    module = Parser(ctx, text).parse_module()
    module.verify()
    functions = tuple(module.body.block.ops)
    if not functions or any(not isinstance(function, func.FuncOp) or len(function.body.blocks) != 1
                            for function in functions):
        raise ValueError("the Gemmini machine stage requires single-block device functions")
    bodies = [_lower_function(function, catalog) for function in functions]
    return "\n".join(("builtin.module {", *bodies, "}")) + "\n"


def _lower_function(function, catalog):
    block = function.body.block
    if (any(arg.type != llvm.LLVMPointerType() for arg in block.args)
            or not isinstance(block.last_op, func.ReturnOp) or block.last_op.operands):
        raise ValueError("Gemmini forward takes ordinary pointers and returns void")
    abi = ", ".join(f"%p{i}: !llvm.ptr" for i in range(len(block.args)))
    name = StringIO()
    Printer(stream=name).print_symbol_name(function.sym_name.data)
    lines = [f"  llvm.func {name.getvalue()}({abi}) {{"]
    for index, op in enumerate(list(block.ops)[:-1]):
        if isinstance(op, builtin.UnregisteredOp) and op.op_name.data == "gemmini_host.fence":
            lines.append('    llvm.inline_asm has_side_effects "fence", "~{memory}" : () -> ()')
            continue
        if not op.name.startswith("gemmini_isa.") or not hasattr(op, "encoded"):
            raise ValueError(f"unsupported Gemmini machine operation {op.name}")
        descriptor = catalog["operations"][op.name.split(".", 1)[1]]
        if descriptor.get("compiler_use", {}).get("policy") == "forbidden":
            raise ValueError(f"{op.name} is forbidden by the selected ISA")
        words = op.encoded()
        word = words["word"]
        if ((word >> 12) & 7) != 3:
            raise ValueError("Gemmini lowering requires the two-source RoCC ABI")
        buffer = op.attributes.get("host_buffer")
        host_address = descriptor["mode"] in ("MVIN", "MVOUT")
        if (host_address != (buffer is not None)
                or host_address and (words.get("rs1", 0) or not 0 <= buffer.value.data < len(block.args))):
            raise ValueError("Gemmini DMA command requires a checked pointer argument")
        a, b = f"%a{index}", f"%b{index}"
        if host_address:
            lines.append(f"    {a} = llvm.ptrtoint %p{buffer.value.data} : !llvm.ptr to i64")
        else:
            lines.append(f"    {a} = llvm.mlir.constant({words.get('rs1', 0)} : i64) : i64")
        lines.append(f"    {b} = llvm.mlir.constant({words.get('rs2', 0)} : i64) : i64")
        asm = f".insn r {word & 127}, 3, {(word >> 25) & 127}, x0, $0, $1"
        lines.append(f'    llvm.inline_asm has_side_effects "{asm}", "r,r,~{{memory}}" {a}, {b} : (i64, i64) -> ()')
    return "\n".join((*lines, "    llvm.return", "  }"))
