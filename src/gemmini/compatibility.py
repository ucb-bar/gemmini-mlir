"""Explicit historical linalg discovery and selected direct lowering.

Normal Gemmini compilation accepts canonical Merlin Interface IR. These hooks
preserve the old source matcher and its original recipes for callers that select
legacy direct compilation explicitly; they do not participate in normal discovery.
"""

from __future__ import annotations

import hashlib

from gemmini.capabilities import describe_legacy as describe

name = "gemmini"


def discovery_identity():
    from gemmini.backend import discovery_identity as active_identity

    return active_identity()


def _recipe(pattern, proof):
    import json
    from gemmini.backend import _implementation_identity

    from merlin.compiler.backend.source_proposals import LoweringRecipe

    numerical = hashlib.sha256(json.dumps(proof, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
    return LoweringRecipe(
        _implementation_identity(),
        "gemmini.single-dense-typed.v1",
        (
            ("pattern", pattern),
            ("readout_proof_sha256", numerical.hexdigest()),
            ("coverage", "complete-single-block-and-ordered-live-tensor-ports"),
            ("resources", "backend-local-legality-checks; no complete device resource envelope"),
        ),
        (("mlir", "typed-region"), ("llvm-dialect", "region"), ("json", "command-plan"), ("json", "provider-record")),
        "logical_tensor_v1",
    )


def _proposals(source, plans, *, resource: str, memory_domain: str):
    """Offer implemented dense patterns without selecting a program partition.

    Existing source matchers supply both the raw contraction and its supported
    complete readout. Their numerical records are compiler claims; Merlin checks
    them independently against the caller-selected target contract.
    """
    import json

    from merlin.compiler.backend.source_proposals import SourceProposal, proposal_boundary, source_numerical_identity
    from merlin.compiler.partition.global_plan import CycleInterval, RegionAlternative

    from gemmini.patterns.regions import _dependencies

    source.revalidate()
    indices = {operation: index for index, operation in enumerate(source.operations)}
    offers = []
    for plan in plans:
        root_index = indices.get(plan.root)
        if root_index is None:
            continue
        bare, _ = _dependencies(plan.root, [plan.root])
        variants = [("raw", "dense", bare, None)]
        if plan.output is not plan.root.results[0] and plan.diagnostic.get("cut") == "requant":
            variants.insert(0, ("fused", "dense-requant", plan.operations, plan.diagnostic))
        for label, pattern, operations, proof in variants:
            if any(operation not in indices for operation in operations):
                continue
            internal = {value for operation in operations for value in operation.results}
            if any(value in internal for value in plan.root.operands[:2]):
                # The actual extracted dense callback requires explicit operand
                # ports; literal-state materialization is not admitted here.
                continue
            nodes = tuple(sorted(indices[operation] for operation in operations))
            # Noncontiguous regions require movement/effect analysis beyond this
            # first protocol route. Retain the ordinary unselected source path.
            if nodes != tuple(range(nodes[0], nodes[-1] + 1)):
                continue
            inputs, outputs = proposal_boundary(source, nodes)
            metadata = (
                ("pattern", pattern),
                ("scratch_scope", "additional host tensor scratch; accelerator local resources checked by backend"),
            )
            if proof is not None:
                metadata += (
                    ("numerical_proof", json.dumps(proof, sort_keys=True, separators=(",", ":"), allow_nan=False)),
                )
            alternative = RegionAlternative(
                id=f"{name}_{label}_{root_index}",
                nodes=nodes,
                implementation=pattern,
                placement=resource,
                cycles=CycleInterval.unknown("provider has no comparable full-region cost model"),
                inputs=inputs,
                outputs=outputs,
                metadata=tuple(sorted(metadata)),
            )
            offers.append(
                SourceProposal(
                    alternative,
                    name,
                    resource,
                    memory_domain,
                    "logical_tensor_v1",
                    source.stamp.source_sha256,
                    tuple(source.operation_ordinals[index] for index in nodes),
                    source_numerical_identity(source, nodes),
                    lowering=_recipe(pattern, proof),
                )
            )
    source.revalidate()
    return tuple(offers)


def legacy_propose(source, *, resource: str, memory_domain: str):
    """Preserve the ordinary unpaged source proposal API."""
    from gemmini.patterns.regions import _contraction_plans

    source.revalidate()
    return _proposals(source, _contraction_plans(source.module), resource=resource, memory_domain=memory_domain)


def legacy_propose_page(source, context, *, cursor=None):
    """Match a bounded roster using Merlin's existing frontier and bound cursor.

    One actual root matcher session may contain several existing theorem calls.
    The source/tensor bounds constrain that session's scope; this trusted Python
    entrypoint does not impose a wall-time or memory limit on those calls.
    """
    from itertools import islice
    from math import prod

    from merlin.compiler.backend.source_proposals import ProposalContext, ProposalPage
    from merlin.compiler.planning.frontiers import discover

    from gemmini.patterns.regions import _contraction_plans

    source.revalidate()
    if (
        type(context) is not ProposalContext
        or context.provider != name
        or context.source_sha256 != source.stamp.source_sha256
        or context.patterns != describe()
        or context.implementation_sha256 != discovery_identity()
    ):
        raise ValueError("proposal context differs from source or active provider implementation")
    budget = context.budget
    alternatives_per_anchor = context.patterns[0].alternatives_per_anchor
    proof_sessions_per_anchor = 1 + alternatives_per_anchor
    if budget.max_candidates < alternatives_per_anchor or budget.max_proof_sessions < proof_sessions_per_anchor:
        raise ValueError(
            "insufficient provider page budget: one atomic raw/fused root needs "
            f"{alternatives_per_anchor} proposal slots and {proof_sessions_per_anchor} proof sessions"
        )
    members = tuple(islice(source.module.walk(), budget.max_source_operations + 1))
    if len(members) > budget.max_source_operations:
        raise ValueError("proposal discovery source operation budget exceeded")
    # Constant decoding and numerical vector work are never admitted for an
    # arbitrarily large tensor, even when the returned page would be tiny.
    oversized = any(
        prod(shape) > budget.max_tensor_elements
        for op in members
        for value in (*op.operands, *op.results)
        if (shape := getattr(value.type, "get_shape", lambda: ())())
    )
    # Reserve one provider proof session plus two independent admission sessions
    # per root. A full root's raw/fused alternatives always travel together.
    roots_per_page = min(
        budget.max_match_visits,
        budget.max_proof_sessions // proof_sessions_per_anchor,
        budget.max_candidates // alternatives_per_anchor,
    )
    report = discover(
        source.module,
        capability_contract={},
        numerical_policy_sha256=context.numerical_policy_sha256,
        max_candidates=roots_per_page,
        cursor=cursor,
        max_region_operations=budget.max_region_operations,
        provider_roots=tuple(dict.fromkeys(op for pattern in context.patterns for op in pattern.root_operations)),
        discovery_context=context.record(),
    )
    offers, reasons, sessions = [], [], 0
    for row in report["candidates"]:
        root = members[row["detail"]["root_ordinal"]]
        if oversized:
            reasons.append(
                {
                    "anchor_ordinal": row["detail"]["root_ordinal"],
                    "status": "budget_exhausted",
                    "category": "tensor_element_budget",
                    "reason": "source tensor exceeds scoped numerical work bound",
                }
            )
            continue
        sessions += 1
        try:
            plans = _contraction_plans(source.module, roots=(root,))
            found = _proposals(source, plans, resource=context.resource, memory_domain=context.memory_domain)
        except ValueError as exc:
            reasons.append(
                {
                    "anchor_ordinal": row["detail"]["root_ordinal"],
                    "status": "refused",
                    "category": "unsupported_implementation",
                    "reason": str(exc),
                }
            )
            source.revalidate()
            continue
        if not found:
            reasons.append(
                {
                    "anchor_ordinal": row["detail"]["root_ordinal"],
                    "status": "no_match",
                    "category": "no_implemented_source_pattern",
                }
            )
        for proposal in found:
            if len(proposal.alternative.nodes) > budget.max_region_operations:
                reasons.append(
                    {
                        "alternative": proposal.alternative.id,
                        "status": "budget_exhausted",
                        "category": "region_operation_budget",
                    }
                )
            else:
                offers.append(proposal)
        for plan in plans:
            if plan.diagnostic.get("refusals") or plan.diagnostic.get("reason"):
                reasons.append(
                    {
                        "anchor_ordinal": row["detail"]["root_ordinal"],
                        "status": "refused",
                        "category": "readout_implementation",
                        "detail": plan.diagnostic,
                    }
                )
    source.revalidate()
    if context.implementation_sha256 != discovery_identity() or context.patterns != describe():
        raise ValueError("provider implementation changed during proposal discovery")
    report["provider_reasons"] = reasons
    report["work"] = {
        "source_operation_scope": len(members),
        "matcher_visits": sessions,
        "provider_proof_sessions": sessions,
        "returned_proposals": len(offers),
        "reserved_shared_admission_sessions": len(offers),
        "bounds": context.record()["budget"],
        "session_scope": ("one root matcher and its existing theorem calls; bounded whole source and tensor sizes"),
        "worker_time_memory_limits": "not_enforced_by_this_trusted_in_process_hook",
    }
    report["scope_incomplete"] = bool(report["next_cursor"]) or any(r["status"] == "budget_exhausted" for r in reasons)
    return ProposalPage(tuple(offers), report)


def legacy_validate_selected(request, selected):
    """Accept the exact chosen implementation or refuse before creating output."""
    from gemmini.backend import validate, _pipeline_options
    from merlin.compiler.frontend.linalg_mlir import parse_mlir_text

    from gemmini.pipelines import _single_device_region
    from gemmini.patterns.regions import _contraction_plans

    validate(request)
    if _pipeline_options(request.options.parameters)[0] != "direct":
        raise ValueError("an admitted logical-region recipe cannot be replaced with typed primitive lowering")
    selected.revalidate(request)
    proposal = selected.admitted.proposal
    pattern = dict(proposal.lowering.guards).get("pattern")
    if proposal.provider != name or proposal.alternative.implementation != pattern:
        raise ValueError("selected implementation is not owned by this provider")
    module = parse_mlir_text(request.source.text)
    plans = _contraction_plans(module)
    if len(plans) != 1:
        raise ValueError("selected implementation has no exact dense source match")
    plan = plans[0]
    realized = "dense-requant" if plan.output is not plan.root.results[0] else "dense"
    proof = plan.diagnostic if realized == "dense-requant" else None
    if pattern != realized or proposal.lowering != _recipe(realized, proof):
        raise ValueError("selected implementation/pipeline/guards changed; rediscover before lowering")
    if _single_device_region(request.source.text) is None:
        raise ValueError("selected implementation cannot lower the complete outlined source and ABI")


def legacy_compile_selected(request, selected):
    from dataclasses import replace
    from gemmini.backend import _compile

    legacy_validate_selected(request, selected)
    result = _compile(request, selected=selected)
    legacy_validate_selected(request, selected)
    return replace(result, metadata={**result.metadata, "selected_lowering": selected.acknowledgment(request, result)})


class LegacySourceBackend:
    """Opt in to the preserved source proposal and direct-compilation contract.

    The facade advertises the historical source domain, so its old discovery
    contexts and recipes never pass through the normal Interface declaration.
    Compilation still requires the caller to select ``gemmini.pipeline=direct``.
    """

    name = "gemmini"
    input_ir = None
    describe = staticmethod(describe)
    propose = staticmethod(legacy_propose)
    propose_page = staticmethod(legacy_propose_page)
    discovery_identity = staticmethod(discovery_identity)

    @staticmethod
    def describe_compiler():
        from gemmini.capabilities import describe_legacy_compiler

        return describe_legacy_compiler()

    @staticmethod
    def _require_direct(request):
        if request.options.parameters.get("gemmini.pipeline") != "direct":
            raise ValueError("legacy source backend requires explicit gemmini.pipeline=direct")

    @staticmethod
    def input_contract(request):
        LegacySourceBackend._require_direct(request)
        return None

    @staticmethod
    def validate(request):
        from gemmini import backend

        LegacySourceBackend._require_direct(request)
        return backend.validate(request)

    @staticmethod
    def compile(request):
        from gemmini import backend

        LegacySourceBackend._require_direct(request)
        return backend.compile(request)

    @staticmethod
    def validate_selected(request, selected):
        from gemmini import backend

        LegacySourceBackend._require_direct(request)
        return backend.validate_selected(request, selected)

    @staticmethod
    def compile_selected(request, selected):
        from gemmini import backend

        LegacySourceBackend._require_direct(request)
        return backend.compile_selected(request, selected)


legacy_source_backend = LegacySourceBackend()
