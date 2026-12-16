"""Bind Merlin's checked shared RHS phases to the Gemmini command ABI."""

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from merlin.common.digest import canonical_sha256, sha256_file
from merlin.compiler.schedule.blocks import Load, Store
from merlin.compiler.schedule.kernel_ir.codegen import emit_c_function
from merlin.compiler.schedule.kernel_ir.ir import InstrDef, InstructionSet, Operand, Ptr, as_expr
from merlin.compiler.schedule.nests.counted import decode_dense_call, encode_dense_call
from merlin.compiler.target.systolic.dense.compact import DenseLoopAdapter, DenseLoopStorage, DenseMemoryView
from merlin.compiler.target.systolic.panels.epochs import DensePanelEpochLaw
from merlin.compiler.target.systolic.panels.pipeline import DRAIN, DenseRetainedReductionAdmission
from merlin.compiler.target.systolic.planning import DenseProblem, DenseResources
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


def _ordered_epoch_support(design, adapter, k_tiles, n_tiles, facts):
    """Use the backend's selected RTL evidence only for disjoint pure phases."""
    source = Path(__file__).parents[2] / "compiler" / "backend" / "conv_ordering.json"
    record = json.loads(source.read_text())
    order = record["ordering"]
    facts_sha256 = sha256_file(facts)
    order_sha256 = canonical_sha256(order)
    queues = record["finite_entries"]
    completion = design.software["programming"]["completion"]
    if (
        facts_sha256 != record["base_facts_sha256"]
        or order_sha256 != record["canonical_ordering_sha256"]
        or order["status"] != "derived"
        or order["unknown"]
        or order["completion_order"]["execute"]["order"] != "in_order"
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
        max_issued_compute_pairs=k_tiles, max_issued_loads=k_tiles * n_tiles,
        pending_compute_pairs=queues["execute"]["value"] // 2, pending_loads=queues["load"]["value"],
    )
    return {"epoch_law": law, "epoch_admission": admission}


def lower(design, mapping, symbol, args, inputs, outputs, *, m, k, n, source_identity, facts=None):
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
    problems = tuple(DenseProblem(m, k, n, dim, dim, dim, *element_bytes) for _ in inputs)
    storages = tuple(DenseLoopStorage(DenseMemoryView("lhs", "operand", spad["row_bytes"], 0, lhs_rows), rhs,
                                      DenseMemoryView("acc", "accumulator", acc["row_bytes"], 0, acc["rows"]))
                     for _ in inputs)
    resources = DenseResources(spad["bytes"], acc["bytes"], max_m_blocks=1, max_n_blocks=1, max_k_blocks=k_tiles,
                               partial_output_tiles=True, partial_output_blocks=True)
    qualification = sha256(Path(__file__).read_bytes()).hexdigest()
    adapter = DenseLoopAdapter(encode_dense_call, decode_dense_call, design.sha256, spec["reduction"], True, True, 64,
                               qualification_identity=qualification)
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
    iset = InstructionSet(design.name, instruction_set, {"i8": "elem_t", "i32": "acc_t"}, "gemmini_fence();")
    body = emit_c_function(result.kernel, iset, symbol=result.kernel.name, index_bits=adapter.index_bits)
    result.revalidate()
    return f"""#include "include/gemmini.h"
_Static_assert(DIM == {dim} && sizeof(elem_t) == 1 && sizeof(acc_t) == 4, "incompatible accelerator");
{body}
void {symbol}({", ".join(args)}) {{
    gemmini_fence();
    gemmini_flush(0);
    gemmini_config_ex(WEIGHT_STATIONARY, NO_ACTIVATION, 0);
    gemmini_config_ld({k});
    gemmini_extended3_config_ld({n}, MVIN_SCALE_IDENTITY, false, 1);
    gemmini_extended_config_st({n} * sizeof(acc_t), NO_ACTIVATION, 1.0f);
    {result.kernel.name}((elem_t *)weight, {", ".join(f"(elem_t *){v}" for v in inputs)}, {", ".join(outputs)});
}}
""", result.realization
