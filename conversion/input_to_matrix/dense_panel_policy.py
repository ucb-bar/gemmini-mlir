"""Use confirmed paired timings only within an exact dense scheduling class."""

from dataclasses import asdict
from pathlib import Path

from xdsl.dialects import func

from merlin.common import cache
from merlin.common.digest import canonical_sha256, is_sha256, sha256_file
from merlin.compiler.frontend import ir
from merlin.compiler.placement.timing_policy import SCHEMA, choose
from merlin.compiler.target.common.library_sources import shared_library_sources

BASELINE = "stream_tiles"
CANDIDATE = "two_window"
PROFILE = "gemmini.raw_dense_panel_profile.v1"


def identity(design, platform, tools):
    """Bind frozen evidence to this implementation, backend platform and RV64 tools."""
    from conversion.input_to_matrix import dense_panels, mixed, raw_matmul, shared_panels
    from merlin.oot.grading.measurement import toolchain_identity
    from merlin.runtime import device_calls, host_calls, toolchain as runtime_toolchain

    modules = (dense_panels, mixed, raw_matmul, shared_panels, device_calls, host_calls, runtime_toolchain)
    header = tools.chipyard / "generators/gemmini/software/gemmini-rocc-tests/include"
    with cache.batched():
        toolchain = toolchain_identity(tools)
        toolchain["tools"] = sorted((Path(path).name, digest) for path, digest in toolchain["tools"].items())
        return {
            "strategy": PROFILE,
            "design_sha256": design.sha256,
            "platform_sha256": canonical_sha256(platform),
            "emitter_sha256": canonical_sha256({module.__name__: sha256_file(module.__file__) for module in modules}),
            "library_sha256": canonical_sha256(shared_library_sources()),
            "toolchain_sha256": canonical_sha256(toolchain),
            "abi_headers_sha256": cache.tree_digest(header),
        }


def whole_entry(module, dispatch):
    """Accept the isolated entry graph for which candidate and baseline were timed."""
    block = ir.entry_function(module).body.block
    call = dispatch.call
    return (
        tuple(block.ops) == (call, block.last_op)
        and isinstance(block.last_op, func.ReturnOp)
        and tuple(block.last_op.operands) == tuple(call.results)
        and tuple(call.operands) == tuple(block.args)
    )


def profile(placed, source):
    """Keep all regimes fixed except the measured extent of the M tail."""
    problem, resources, storage, _ = source
    return {
        "schema": PROFILE,
        "mapping": placed.mapping,
        "tile": [problem.tile_m, problem.tile_k, problem.tile_n],
        "tile_counts": list(problem.tiles),
        "fixed_k_n": [problem.k, problem.n],
        "tail_pattern": [
            bool(problem.m % problem.tile_m),
            bool(problem.k % problem.tile_k),
            bool(problem.n % problem.tile_n),
        ],
        "element_bytes": [problem.lhs_bytes, problem.rhs_bytes, problem.accumulator_bytes],
        "storage": asdict(storage),
        "resources": asdict(resources),
        "m": problem.m,
    }


def preference(policy, current, source_profile):
    """Require a current matching measured rule, independently of dispatch legality."""
    if policy.get("identity") != current:
        return False, "the frozen timing policy belongs to a different platform, compiler or toolchain"
    selected = choose(policy, current, source_profile, baseline=BASELINE, legal=(CANDIDATE,))
    if selected != CANDIDATE:
        return False, "no confirmed timing preference for this source geometry and resource class"
    return True, None


def policy_digest(policy):
    """Identify the exact policy values independently of JSON formatting."""
    if (not isinstance(policy, dict) or policy.get("schema") != SCHEMA
            or not isinstance(policy.get("rules"), dict) or not is_sha256(policy.get("runner"))):
        raise ValueError("expected a frozen dense panel timing policy")
    return canonical_sha256(policy)
