"""Opt-in paired evaluation of executable convolution schedules."""

from dataclasses import asdict

from xdsl.dialects import bufferization, func, memref

from merlin.common.digest import is_sha256, sha256_file, write_pretty_json
from merlin.compiler.frontend import ir
from merlin.compiler.placement.experiment import TrialUnavailable, compare_choices
from merlin.contracts import load_design
from merlin.infra.processes import run
from merlin.oot.engines import Outcome, select
from merlin.oot.grading import dispatch_commands, dispatch_trace, measurement, phase, rtlchecks
from merlin.oot.repository.dispatch_checks import requirements, verify_program
from merlin.runtime import abi
from merlin.runtime.elf import replay_elf
from merlin.runtime.toolchain import Tools

from conversion.input_to_matrix.mixed import ROLLING_SCHEDULES, compile_mixed

BASELINE = "direct_overlap"
SCHEMA = "gemmini.convolution_schedule_trials.v1"


def _physical_dispatches(source, directory, mixed, needed, tools, timeout):
    """Recover physical trace ports from a rechecked host graph and device object."""
    if mixed.get("program_schedule_lowering") != "program-schedule-lowering.json":
        raise ValueError("convolution timing requires a checked native program schedule")
    proof_path = directory / "program-schedule-lowering.json"
    proof = measurement.read(proof_path)
    artifact = directory / "forward.o"
    device = directory / "dispatches.o"
    device_sha = sha256_file(device)
    if (mixed.get("artifact") != artifact.name or mixed.get("artifact_sha256") != sha256_file(artifact)
            or proof.get("device_object_sha256") != device_sha):
        raise ValueError("convolution timing objects differ from the checked dispatch lowering")
    nm = tools.bin / f"{tools.cc.name.removesuffix('-gcc')}-nm"

    def defined(path):
        table = run([nm, "--defined-only", "--format=posix", path], timeout=timeout)
        return {fields[0] for line in table.output.splitlines()
                if len(fields := line.split()) >= 2 and fields[1].lower() == "t"}

    symbols = {str(index): dispatch["symbol"] for index, dispatch in enumerate(mixed["dispatches"])}
    host = (directory / "host.graph.mlir").read_text()
    checked = verify_program(source, host, symbols, device_symbols=defined(device) & defined(artifact))
    if checked | {"device_object_sha256": device_sha} != proof:
        raise ValueError("native convolution program schedule differs from the compiled proof")

    module = ir.parse(host, dialects=(bufferization.Bufferization, memref.MemRef))
    calls = {op.callee.root_reference.data: op for op in ir.entry_function(module).body.block.ops
             if isinstance(op, func.CallOp)}
    rows = []
    for index, (inputs, outputs, *_rest) in needed.items():
        symbol = symbols[str(index)]
        ports = []
        for value, (logical, *_layout) in zip(calls[symbol].operands, inputs + outputs, strict=True):
            physical = value.type
            if (not isinstance(physical, memref.MemRefType)
                    or physical != memref.MemRefType(logical.element_type, physical.get_shape())
                    or min(physical.get_shape(), default=0) < 1):
                raise ValueError("convolution trace requires static dense call buffers")
            ports.append({"element": str(physical.element_type), "shape": list(physical.get_shape())})
        rows.append({"index": index, "symbol": symbol, "inputs": ports[:len(inputs)], "outputs": ports[len(inputs):]})
    return rows, sha256_file(proof_path)


def tune_mixed_convolution(source, design_path, destination, inputs, goldens, *, budget=2, repeats=2, timeout=90):
    """Compile, measure and confirm normal backends on one exact placed program.

    The measured winner applies to this source, input and pinned warming/timing
    scope. Call this during tuning with independent goldens. Explicit normal
    compilation has no timing dependency.
    """
    if type(budget) is not int or not 0 <= budget <= len(ROLLING_SCHEDULES) or type(repeats) is not int or repeats < 2:
        raise ValueError("bounded convolution tuning needs zero to two trials and at least two paired repeats")
    source_sha = sha256_file(source)
    text = source.read_text()
    from merlin.compiler.placement.outlined import UNITS

    if UNITS not in ir.parse(text).attributes:
        raise ValueError("convolution tuning requires standard placed MLIR with a checked native program schedule")
    contracts = {}
    needed = requirements(text, contracts=contracts)
    windows = {index for index, row in contracts.items() if row.get("window")}
    if not windows:
        raise ValueError("convolution tuning requires a checked direct convolution")
    params = abi.signature(text)
    design = load_design(design_path)
    target = design_path.parent
    tools = Tools.find()
    protocol = rtlchecks.protocol_for(design.name, target)
    engines = {name: select(design.name, engine=name, tools=tools, design=target).engine_build
               for name in ("spike", "spike-timing")}
    if any(not row.get("pinned") or row.get("state") != "match" for row in engines.values()):
        raise ValueError("convolution tuning requires pinned functional and cycle-approximate engines")
    destination.mkdir(parents=True, exist_ok=False)
    harness_sources = phase.harness(destination, params, inputs, goldens, exact_float=True, warmup=True)
    arms, refused, counters = {}, {}, {}
    scope_sha = None

    for choice in (BASELINE, *ROLLING_SCHEDULES[:budget]):
        directory = destination / choice
        mixed = compile_mixed(source, design_path, directory, convolution=choice, timeout=timeout)
        if mixed["input_sha256"] != source_sha or mixed["design_sha256"] != design.sha256:
            raise ValueError("convolution trial source or design changed during compilation")
        if choice != BASELINE and not any(row["path"] == choice for row in mixed["dispatches"]):
            refused[choice] = [row["schedule_fallback"]["reason"] for row in mixed["dispatches"]
                               if "schedule_fallback" in row]
            continue
        rows, proof_sha = _physical_dispatches(text, directory, mixed, needed, tools, timeout)
        elf = directory / "forward.elf"
        if error := tools.link([*harness_sources, directory / mixed["artifact"]], elf, host=True):
            raise ValueError(f"{choice} could not be linked: {error}")
        arms[choice] = (directory, elf, mixed, rows, proof_sha)
        counters[choice] = 0

    def measure(options):
        nonlocal scope_sha
        choice, = options
        directory, elf, mixed, rows, proof_sha = arms[choice]
        counters[choice] += 1
        replay_dir = directory / f"trial-{counters[choice]}"
        replay = replay_elf(elf, design.name, tuple(engines), replay_dir, tools=tools, design=target, timeout_s=timeout)
        functional, timing = replay["runs"]
        if any(row["engine_build"] != engines[row["engine"]] for row in replay["runs"]):
            raise ValueError("convolution trial timing or functional engine changed")
        if (not functional["passed"] or not timing["passed"]
                or not measurement.genuine_cycles(timing["timed_cycles"])):
            raise TrialUnavailable(f"{choice} did not produce exact results and a complete timing sample")
        timing_path = replay_dir / "spike-timing" / "spike-timing.json"
        report = measurement.read(timing_path)
        digest = replay["elf_sha256"]
        cycles = timing["timed_cycles"]
        scope = measurement.counter_scope(report)
        if (report.get("elf_sha256") != digest or scope.get("elf_sha256") != digest
                or report.get("timing_complete") is not True or report.get("execution_completed") is not True
                or report.get("estimated_cycles") != cycles or not is_sha256(scope.get("scope_sha256"))
                or report.get("model_sha256") != engines["spike-timing"]["sha256"]["model"]):
            raise TrialUnavailable(f"{choice} lacks complete ELF-bound counter evidence")
        scope_sha = scope_sha or scope["scope_sha256"]
        if scope["scope_sha256"] != scope_sha:
            raise ValueError("convolution trial timing scope changed")
        outcome = Outcome(choice, "", {}, True, cycles=cycles, elf=elf, sha256=digest,
                          profile={"report": str(timing_path)})
        try:
            calls = dispatch_trace.capture(outcome, rows, tools, design.name, target, timeout=timeout)
            checks = {row["symbol"]: dispatch_commands.verify(design, protocol, row, contracts[row["index"]],
                                                              *calls[row["symbol"]]) for row in rows}
        except ValueError as error:
            raise TrialUnavailable(f"{choice}: {error}") from error
        for index in windows:
            dispatch = mixed["dispatches"][index]
            if (ring := dispatch.get("rolling_window")) and (
                checks[dispatch["symbol"]]["fences"] != sum(ring["physical"]["fences"].values())
            ):
                raise TrialUnavailable(f"{choice} executed a different number of fences from the checked plan")
        return {"cycles": cycles, "elf_sha256": digest, "timing_sha256": sha256_file(timing_path),
                "replay": (replay_dir / "elf-replay.json").relative_to(destination).as_posix(),
                "program_schedule_lowering_sha256": proof_sha, "physical_dispatches": rows, "commands": checks}

    # Establish fallback correctness even if every optimization is unavailable.
    incumbent = measure([BASELINE])
    search = {"class": "convolution", "sites": sorted(windows), "baseline": BASELINE,
              "options": {choice: [choice] for choice in arms}, "complete_for_candidates": True}
    selected, trials = compare_choices([search], [BASELINE], measure, budget, repeats)
    status = "budget_zero" if not budget else ("no_eligible_rolling" if refused and len(arms) == 1 else trials["status"])
    selected_path, _, mixed, _, _ = arms[selected[0]]
    result = {"schema": SCHEMA, "source_sha256": source_sha, "design_sha256": design.sha256,
              "parameters": [asdict(param) for param in params],
              "inputs_and_golden_sha256": sha256_file(destination / "capture.bin"),
              "engines": engines, "protocol": measurement.WARM_PROTOCOL, "scope_sha256": scope_sha,
              "baseline": incumbent, "unavailable": refused, "trials": trials, "selected": selected[0], "status": status,
              "artifact": (selected_path / mixed["artifact"]).relative_to(destination).as_posix(),
              "artifact_sha256": mixed["artifact_sha256"]}
    write_pretty_json(destination / "convolution-tuning.json", result)
    return result
