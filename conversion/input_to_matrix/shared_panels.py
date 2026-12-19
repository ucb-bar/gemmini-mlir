"""Bind Merlin's checked shared RHS phases to the Gemmini command ABI."""

import json
from dataclasses import replace
from pathlib import Path

from merlin.common.digest import canonical_sha256, sha256_file
from merlin.compiler.schedule.blocks import Load, Store
from merlin.compiler.schedule.kernel_ir.ir import InstrDef, Operand, Ptr, as_expr
from merlin.compiler.schedule.nests.counted import decode_dense_call, encode_dense_call
from merlin.compiler.target.systolic.dense.compact import DenseLoopAdapter, DenseLoopStorage, DenseMemoryView
from merlin.compiler.target.systolic.dense.verification import DenseVerificationUnavailable
from merlin.compiler.target.systolic.panels.epochs import DensePanelEpochLaw
from merlin.compiler.target.systolic.panels.pipeline import DRAIN, DenseRetainedReductionAdmission
from merlin.compiler.target.systolic.planning import DenseProblem, DenseResources
from merlin.compiler.target.systolic.shared_operands.row_join import (
    DenseRowTransfer, DenseRowTransfers, schedule_dense_row_join,
)
from merlin.compiler.target.systolic.shared_operands.shared_rhs import DenseRHSReuseLaw, schedule_dense_shared_rhs_panels


def _command(name, operands, emit):
    ports = operands.split()
    return InstrDef(name, tuple(Operand(port, "ptr" if port == "host" else "int") for port in ports),
                    lambda values: emit(dict(zip(ports, values, strict=True))))


COMMANDS = {
    "lhs_load": _command("lhs_load", "block0 block1 dram_row dram_col rows cols row step host",
                         lambda a: f"gemmini_extended_mvin({a['host']}, {a['row']}, {a['cols']}, {a['rows']});"),
    "weight_load": _command("weight_load", "block0 block1 dram_row dram_col rows cols row step host",
                            lambda a: f"gemmini_extended_mvin2({a['host']}, {a['row']}, {a['cols']}, {a['rows']});"),
    "preload": _command("preload", "block0 block1 weight_row accumulator_row accumulate rows cols weight_rows",
                        lambda a: "gemmini_extended_preload("
                        f"{a['weight_row']}, ((1u << 31) | ((unsigned){a['accumulate']} << 30) | {a['accumulator_row']}), "
                        f"{a['cols']}, {a['weight_rows']}, {a['cols']}, {a['rows']});"),
    "compute": _command("compute", "block0 block1 input_row rows cols",
                        lambda a: f"gemmini_extended_compute_preloaded({a['input_row']}, GARBAGE_ADDR, "
                        f"{a['cols']}, {a['rows']}, DIM, DIM);"),
    "store": _command("store", "dram_row dram_col rows cols accumulator_row host",
                      lambda a: f"gemmini_extended_mvout({a['host']}, ((1u << 31) | (1u << 29) | {a['accumulator_row']}), "
                      f"{a['cols']}, {a['rows']});"),
    DRAIN: _command(DRAIN, "", lambda _: "gemmini_fence();"),
}


def _ordered_epoch_support(design, adapter, k_tiles, load_tiles, facts, *, output_ports=1):
    """Use the backend's selected RTL evidence only for disjoint pure phases."""
    source = Path(__file__).parents[2] / "compiler" / "backend" / "conv_ordering.json"
    record = json.loads(source.read_text())
    order = record["ordering"]
    if not Path(facts).is_file():
        return {}
    facts_sha256 = sha256_file(facts)
    order_sha256 = canonical_sha256(order)
    programming = design.software["programming"]
    queues = record["finite_entries"]
    completion = programming["completion"]
    if (
        facts_sha256 != record["base_facts_sha256"]
        or order_sha256 != record["canonical_ordering_sha256"]
        or order["status"] != "derived"
        or order["unknown"]
        or order["completion_order"]["execute"]["order"] != "in_order"
        or (output_ports > 1 and (
            order["completion_order"]["store"]["order"] != "in_order"
            or completion["buffers"] != "platform_host_visibility"
            or programming["hazard_policy"] != "hardware_reservation_station"
        ))
        or completion["engine"]["load"] != "local rows written"
        or completion["engine"]["store"] != "local rows dispatched"
        or any(queues[unit]["status"] != "derived" or queues[unit]["value"] < 1
               for unit in ("load", "execute", "store"))
    ):
        return {}
    facts_document = json.loads(Path(facts).read_text())
    if (
        facts_document["inputs"]["target"] != design.name
        or facts_document["inputs"]["generic_hw_sha256"] != order["provenance"]["core_hw_generic"]["sha256"]
        or facts_document["facts"]["simulation_correspondence"]["status"] != "structurally_equivalent"
        or queues["execute"]["value"] < 2
    ):
        return {}
    identity = f"gemmini:checked-pure-phases:{facts_sha256}:{order_sha256}"
    law = DensePanelEpochLaw(
        adapter.configuration_identity, adapter.numerical_policy_identity, identity,
        # Disjoint loads and full fences at boundaries obviate cross-queue
        # overlap. The pure phase verifier checks every local footprint.
        local_read_after_write=True, local_write_after_read=True, ordered_accumulator_writes=True,
        accumulator_result_visibility=True, ordered_configuration_capture=True, finite_queue_progress=True,
        complete_device_drain=True, exclusive_private_state=True,
    )
    admission = DenseRetainedReductionAdmission(
        adapter.configuration_identity, adapter.numerical_policy_identity, identity,
        max_issued_compute_pairs=k_tiles, max_issued_loads=k_tiles * load_tiles,
        pending_compute_pairs=queues["execute"]["value"] // 2, pending_loads=queues["load"]["value"],
        max_issued_readouts=output_ports, pending_readouts=queues["store"]["value"],
        readout_configuration="ordered_snapshot_before_store_issue" if output_ports > 1 else "separate_drained_readout",
    )
    return {"epoch_law": law, "epoch_admission": admission}


def _transfer_limits(design, instruction, payload, local_prefix, capacity):
    isa, = (item for item in design.isa["instructions"] if item["id"] == instruction)
    form, = (item for item in isa["payloads"] if item["name"] == payload)
    register, = (item for item in form["registers"] if item["register"] == "rs2")
    fields = {field["name"]: field for field in register["fields"]}
    row, rows, cols = (fields[f"{local_prefix}_{suffix}"] for suffix in ("row", "rows", "columns"))
    return DenseRowTransfer(min(capacity, 1 << row["width"]), (1 << rows["width"]) - 1,
                            (1 << cols["width"]) - 1, row["step"])


class _C:
    """Render the integer SSA consumed by the Gemmini command callbacks."""

    def __init__(self):
        self.lines = []
        self.depth = 1
        self.loops = 0

    def line(self, text):
        self.lines.append("    " * self.depth + text)

    def op(self, kind, lhs, rhs):
        token = {"add": "+", "mul": "*"}[kind]
        return f"({lhs} {token} {rhs})"

    def cmp(self, kind, lhs, rhs):
        if kind != "eq":
            raise ValueError(f"unsupported command comparison {kind}")
        return f"({lhs} == {rhs})"

    def select(self, condition, lhs, rhs):
        return f"({condition} ? {lhs} : {rhs})"

    def pointer(self, base, offset):
        return f"((uint8_t *){base} + {offset})"

    def loop(self, lower, upper, step, body):
        index = f"command_index{self.loops}"
        self.loops += 1
        self.line(f"for (int64_t {index} = {lower}; {index} < {upper}; {index} += {step}) {{")
        self.depth += 1
        body(index)
        self.depth -= 1
        self.line("}")


def render_dense_commands(result, instructions, *, dim):
    """Render one verified counted kernel using the backend's Gemmini command ABI."""
    from merlin.compiler.target.common.loops.scf_commands import emit_scf_commands, materialize_scf_commands

    result.revalidate()
    kernel = result.kernel
    module = materialize_scf_commands(kernel)
    builder = _C()
    c_types = {"i8": "elem_t", "i32": "acc_t"}
    parameters = ", ".join(f"{c_types[arg.dtype]} *{arg.name}" for arg in kernel.args)

    def lower_call(instruction, operands, metadata):
        command = instructions[instruction]
        if tuple(operands) != command.operand_names() or metadata.unit is not None:
            raise ValueError("SCF command does not match the target emitter ABI")
        builder.line(command.render_c(list(operands.values())))

    emit_scf_commands(module, builder, lower_call, tensors={arg.name: arg.name for arg in kernel.args})
    result.revalidate()
    body = "\n".join(builder.lines)
    source = f"""#include "include/gemmini.h"
_Static_assert(DIM == {dim} && sizeof(elem_t) == 1 && sizeof(acc_t) == 4, "incompatible accelerator");
static void {kernel.name}({parameters}) {{
{body}
    gemmini_fence();
}}
"""
    return source, kernel, module


def configure_dense(k, n, *, drain=False):
    """Configure the untransposed, unscaled DIM tile ABI."""
    post_config = "\n    gemmini_fence();" if drain else ""
    return f"""    gemmini_fence();
    gemmini_flush(0);
    gemmini_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0);
    gemmini_config_ld({k});
    gemmini_extended3_config_ld({n}, MVIN_SCALE_IDENTITY, false, 1);
    gemmini_extended_config_st({n} * sizeof(acc_t), NO_ACTIVATION, 1.0f);{post_config}"""


def _render(result, instructions, symbol, args, inputs, outputs, *, dim, k, n):
    source, kernel, module = render_dense_commands(result, instructions, dim=dim)
    return source + f"""
void {symbol}({", ".join(args)}) {{
{configure_dense(k, n)}
    {kernel.name}((elem_t *)weight, {", ".join(f"(elem_t *){v}" for v in inputs)}, {", ".join(outputs)});
}}
""", kernel, module


def lower(design, mapping, symbol, args, inputs, outputs, *, m, k, n, source_identity, facts=None, row_join=None):
    spec = design.software["mappings"][mapping]
    dim = spec["tile"][0]
    spad = design.memory(spec["operand_storage"])
    acc = design.memory(spec["result_storage"])
    k_tiles = (k + dim - 1) // dim
    lhs_rows = k_tiles * dim
    rhs_rows = spad["rows"] - lhs_rows
    panel_tile_limit = rhs_rows // lhs_rows
    if panel_tile_limit < 1:
        return None
    rhs = DenseMemoryView("rhs", "operand", spad["row_bytes"], lhs_rows, rhs_rows)
    element_bytes = (spad["row_bytes"] // dim, spad["row_bytes"] // dim, acc["row_bytes"] // dim)
    if element_bytes != (1, 1, 4):
        return None
    storage = DenseLoopStorage(DenseMemoryView("lhs", "operand", spad["row_bytes"], 0, lhs_rows), rhs,
                               DenseMemoryView("acc", "accumulator", acc["row_bytes"], 0, acc["rows"]))
    resources = DenseResources(spad["bytes"], acc["bytes"], max_m_blocks=1, max_n_blocks=1, max_k_blocks=k_tiles,
                               partial_output_tiles=True, partial_output_blocks=True)
    qualification = sha256_file(__file__)
    adapter = DenseLoopAdapter(encode_dense_call, decode_dense_call, design.sha256, spec["reduction"], True, True, 64,
                               qualification_identity=qualification)
    if row_join is not None:
        if facts is None or len(outputs) < 2:
            return None
        # The ordinary connector bufferizes the inputs read-only and allocates
        # a fresh output buffer for each original result parameter.
        ordering = _ordered_epoch_support(design, adapter, k_tiles, len(inputs) + 1, facts, output_ports=len(outputs))
        if not ordering:
            return None
        admission, epoch_law = (ordering[key] for key in ("epoch_admission", "epoch_law"))
        transfers = DenseRowTransfers(
            admission.qualification_identity,
            _transfer_limits(design, "MVIN", "move_in", "destination", spad["rows"]),
            _transfer_limits(design, "MVIN2", "move_in", "destination", spad["rows"]),
            _transfer_limits(design, "MVOUT", "mvout", "source", acc["rows"]),
        )
        try:
            result = schedule_dense_row_join(
                row_join, design, resources, storage, adapter, admission, epoch_law, transfers,
                name=f"{symbol}_rows", external_buffers_disjoint=True, static_budget=256,
            )
        except DenseVerificationUnavailable:
            return None
        if result is None:
            return None
        left_arguments = {product.operands[0]: name for product, name in zip(row_join.projections(), inputs, strict=True)}
        rhs_argument = result.report["original_rhs_argument"]
        if tuple("weight" if index == rhs_argument else left_arguments[index]
                 for index in result.argument_order) != ("weight", *inputs):
            raise ValueError("checked joined-row argument order differs from the source dispatch order")
        return _render(result, COMMANDS, symbol, args, inputs, outputs, dim=dim, k=k, n=n), result.report
    problems = (DenseProblem(m, k, n, dim, dim, dim, *element_bytes),) * len(inputs)
    storages = (storage,) * len(inputs)
    law = DenseRHSReuseLaw(
        adapter.configuration_identity, adapter.numerical_policy_identity, qualification, qualification,
        rhs_unchanged_by_member_operations=True, independent_member_interleaving=True,
        suppressed_loads_no_faults=True, suppressed_loads_no_extra_observations=True,
    )

    def encode(member, op):
        call = encode_dense_call(op)
        if type(op) is Load:
            name, stride = ("rhs", n) if member is None else (f"lhs{member}", k)
            pointer = Ptr(name, as_expr(op.dram_row) * stride + op.dram_col)
        elif type(op) is Store:
            pointer = Ptr(f"output{member}", (as_expr(op.dram_row) * n + op.dram_col) * 4)
        else:
            pointer = None
        owner = "common" if member is None else str(member)
        operands = call.args if pointer is None else (*call.args, ("host", pointer))
        return replace(call, instr=f"{owner}_{call.instr}", args=operands)

    def project(call):
        owner, mnemonic = call.instr.split("_", 1)
        member = None if owner == "common" else int(owner)
        operands = tuple(row for row in call.args if row[0] != "host")
        return member, decode_dense_call(replace(call, instr=mnemonic, args=operands))

    ordering = {} if facts is None else _ordered_epoch_support(
        design, adapter, k_tiles, min(panel_tile_limit, (n + dim - 1) // dim), facts,
    )
    result = schedule_dense_shared_rhs_panels(
        problems, resources, storages, adapter, encode_member=encode, project_member=project, source_identity=source_identity,
        name=f"{symbol}_panels", dtypes=("i8", "i8", "i32"), static_budget=256, external_buffers_disjoint=True,
        retention_law=law, panel_tile_limit=panel_tile_limit, **ordering,
    )
    if result is None:
        return None
    instruction_set = {DRAIN: COMMANDS[DRAIN]}
    for owner in ("common", *(str(i) for i in range(len(inputs)))):
        instruction_set.update({f"{owner}_{name}": definition for name, definition in COMMANDS.items() if name != DRAIN})
    return _render(result, instruction_set, symbol, args, inputs, outputs, dim=dim, k=k, n=n), result.realization
