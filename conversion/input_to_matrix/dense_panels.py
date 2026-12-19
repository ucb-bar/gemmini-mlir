"""Qualify and lower an opt-in two-window signed matrix dispatch."""

from dataclasses import replace
import json
from pathlib import Path

from conversion.input_to_matrix.shared_panels import COMMANDS, configure_dense, render_dense_commands
from merlin.common.digest import canonical_sha256, sha256_bytes
from merlin.compiler.ir.certificates import ir_digest
from merlin.compiler.schedule.blocks import Load, Store
from merlin.compiler.schedule.kernel_ir.ir import Ptr, as_expr
from merlin.compiler.schedule.nests.counted import decode_dense_call, encode_dense_call
from merlin.compiler.target.systolic.dense.compact import DenseLoopAdapter, DenseLoopStorage, DenseMemoryView
from merlin.compiler.target.systolic.dense.source import DenseSourceUnavailable, read_zero_seeded_integer_matmul
from merlin.compiler.target.systolic.dense.verification import DenseVerificationUnavailable
from merlin.compiler.target.systolic.panels.pipeline import DensePanelOverlapAdmission
from merlin.compiler.target.systolic.panels.ready_schedule import schedule_dense_pipeline
from merlin.compiler.target.systolic.planning import DenseProblem, DenseResources


_ORDERING = Path(__file__).parents[2] / "compiler" / "backend" / "conv_ordering.json"
_ORDERING_FILE_SHA256 = "fc44026a6df2aa501753ab367115d8b64f1d5342705f8a8f682c73c11878b952"
_DESIGN_SHA256 = "42b66787397bb3ac79a6d980d3dcd9a98e9d012ed56fd11a6bf80305963ab8d8"
_READERS = ("PRELOAD.weight_spad", "COMPUTE_PRELOADED.a_spad")
_WRITERS = ("MVIN.spad_addr", "MVIN2.spad_addr")


class PanelsUnavailable(ValueError):
    """The selected platform or dispatch cannot use automatic panel overlap."""


def select_platform(design, facts):
    """Bind the experimental RV64/Gemmini platform and its original RTL evidence."""
    if facts is None:
        raise PanelsUnavailable("two-window overlap needs the pinned RTL facts")
    if design.sha256 != _DESIGN_SHA256:
        raise PanelsUnavailable("the design differs from the qualified signed INT8 Gemmini platform")
    try:
        ordering_bytes = _ORDERING.read_bytes()
        facts_bytes = Path(facts).read_bytes()
    except OSError as error:
        raise PanelsUnavailable("the pinned RTL facts or backend ordering evidence are unavailable") from error
    if sha256_bytes(ordering_bytes) != _ORDERING_FILE_SHA256:
        raise PanelsUnavailable("the backend ordering receipt differs from the qualified platform")
    evidence = json.loads(ordering_bytes)
    facts_sha256 = sha256_bytes(facts_bytes)
    if facts_sha256 != evidence["base_facts_sha256"]:
        raise PanelsUnavailable("the RTL facts differ from the selected ordering receipt")
    rtl = json.loads(facts_bytes)
    ordering = evidence["ordering"]
    core = ordering["provenance"]["core_hw_generic"]["sha256"]
    ordering_sha256 = canonical_sha256(ordering)
    if (ordering_sha256 != evidence["canonical_ordering_sha256"] or ordering["status"] != "derived"
            or ordering["unknown"] or rtl["inputs"]["target"] != design.name
            or rtl["inputs"]["generic_hw_sha256"] != core
            or rtl["facts"]["simulation_correspondence"]["status"] != "structurally_equivalent"):
        raise PanelsUnavailable("the RTL and ordering receipt lack the selected structural correspondence")

    mapping = design.software["mappings"]["matmul"]
    meshes = [row for row in rtl["facts"]["arrays"] if row["name"] == "mesh"]
    if len(meshes) != 1 or [meshes[0]["rows"], meshes[0]["cols"]] != mapping["tile"][:2]:
        raise PanelsUnavailable("the RTL mesh does not match the selected tile")
    memories = {row["name"]: row for row in rtl["facts"]["memories"]}
    for name in (mapping["operand_storage"], mapping["result_storage"]):
        declared, observed = design.memory(name), memories[name]
        row_bytes = observed["row_bytes"] if "row_bytes" in observed else observed["row_bits_rtl"] // 8
        if (declared["banks"], declared["rows"], declared["row_bytes"]) != (
            observed["banks"], observed["banks"] * observed["depth"], row_bytes,
        ):
            raise PanelsUnavailable(f"the RTL memory geometry differs from the declared {name}")

    tracked = {
        (row["older"], row["younger"]) for row in ordering["cross_queue"]
        if row["space"] == "scratchpad" and row["tracked"] is True
        and row["disjoint"] == "issue" and row["overlap"] == "completion"
    }
    if (any((reader, writer) not in tracked for reader in _READERS for writer in _WRITERS)
            or ordering["completion_order"]["execute"]["order"] != "in_order"):
        raise PanelsUnavailable("the reservation station lacks the required disjoint producer/consumer ordering")
    queues = evidence["finite_entries"]
    if any(queues[unit]["status"] != "derived" or type(queues[unit]["value"]) is not int
           or queues[unit]["value"] < bound for unit, bound in (("execute", 2), ("load", 1), ("store", 1))):
        raise PanelsUnavailable("the reservation station lacks finite derived queue bounds")
    return {
        "platform": "fire-aligned-30mhz",
        "status": "experimental",
        "ordering_record_sha256": _ORDERING_FILE_SHA256,
        "facts_sha256": facts_sha256,
        "ordering_sha256": ordering_sha256,
        "core_hw_sha256": core,
        "execute_entries": queues["execute"]["value"],
        "load_entries": queues["load"]["value"],
        "store_entries": queues["store"]["value"],
        "completion": "full Gemmini fence on the selected RV64 platform",
        "configuration": "uniform untransposed weight-stationary state, drained before first operand loads",
    }


def read_problem(placed, design):
    """Check one original raw source and derive its geometry and storage."""
    product, = placed.projections()
    if set(product.operands) != {0, 1} or len(placed.block.args) != 2:
        raise PanelsUnavailable("overlap requires two independently named tensor input ports")
    ports = (*product.operands, 2)
    operation = placed.block.last_op.operands[0].owner
    try:
        m, k, n = read_zero_seeded_integer_matmul(operation)
    except DenseSourceUnavailable as error:
        raise PanelsUnavailable(str(error)) from error

    mapping = design.software["mappings"][placed.mapping]
    tm, tk, tn = mapping["tile"]
    operand = design.memory(mapping["operand_storage"])
    accumulator = design.memory(mapping["result_storage"])
    half = operand["rows"] // 2
    storage = DenseLoopStorage(
        DenseMemoryView("lhs", "operand", operand["row_bytes"], 0, half),
        DenseMemoryView("rhs", "operand", operand["row_bytes"], half, operand["rows"] - half),
        DenseMemoryView("acc", "accumulator", accumulator["row_bytes"], 0, accumulator["rows"]),
    )
    problem = DenseProblem(m, k, n, tm, tk, tn, 1, 1, 4)
    resources = DenseResources(operand["bytes"], accumulator["bytes"],
                               partial_output_tiles=True, partial_output_blocks=True)
    return problem, resources, storage, ports


def lower(placed, design, symbol, platform):
    """Search generic panel plans and emit the verified result through SCF."""
    problem, resources, storage, ports = read_problem(placed, design)
    m, k, n = problem.m, problem.k, problem.n
    tm = problem.tile_m
    mapping = design.software["mappings"][placed.mapping]

    def encode(op):
        call = encode_dense_call(op)
        if isinstance(op, Load):
            role, stride = ("lhs", k) if op.role == "lhs" else ("rhs", n)
            pointer = Ptr(role, as_expr(op.dram_row) * stride + op.dram_col)
        elif isinstance(op, Store):
            pointer = Ptr("output", (as_expr(op.dram_row) * n + op.dram_col) * 4)
        else:
            return call
        return replace(call, args=(*call.args, ("host", pointer)))

    def decode(call):
        return decode_dense_call(replace(call, args=tuple(row for row in call.args if row[0] != "host")))

    qualification = "gemmini:experimental-two-window:" + canonical_sha256(platform)
    adapter = DenseLoopAdapter(encode, decode, design.sha256, mapping["reduction"], True, True, 64,
                               qualification_identity=qualification)
    compute_pairs = platform["execute_entries"] // 2
    loads = platform["load_entries"]
    admission = DensePanelOverlapAdmission(
        adapter.configuration_identity, adapter.numerical_policy_identity, qualification,
        compute_pairs, loads, compute_pairs, loads,
    )
    # The placed runtime lends read-only input buffers and allocates a fresh output.
    # The two inputs can alias each other, which introduces no write dependency.
    try:
        result = schedule_dense_pipeline(
            problem, resources, storage, adapter, name=f"{symbol}_panels", dtypes=("i8", "i8", "i32"),
            source_identity=ir_digest(placed.function), external_buffers_disjoint=True,
            pipeline_admission=admission, automatic_panels=8, static_budget=384, timeout_ms=20_000,
        )
    except DenseVerificationUnavailable as error:
        raise PanelsUnavailable(str(error)) from error
    if result is None:
        raise PanelsUnavailable("no checked dense schedule fits the selected bounds")
    feedback = result.realization["automatic_panels"]
    if feedback["selected"] != "two_window":
        return None, feedback
    source, kernel, module = render_dense_commands(result, COMMANDS, dim=tm)
    source += f"""
void {symbol}(const elem_t *lhs, const elem_t *rhs, acc_t *output) {{
{configure_dense(k, n, drain=True)}
    {kernel.name}((elem_t *)lhs, (elem_t *)rhs, output);
}}
"""
    return (source, {"kernel": kernel, "module": module, "ports": ports}), result.realization
