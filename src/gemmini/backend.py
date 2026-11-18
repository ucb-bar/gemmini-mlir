"""Gemmini target extension over Merlin's canonical Interface IR boundary.

Merlin owns upstream capture, matching, fusion and partitioning. The normal
provider consumes a complete canonical Interface region; historical direct,
source-function and primitive routes require explicit pipeline selection.
"""

from __future__ import annotations

import hashlib

from gemmini.capabilities import describe as describe, describe_compiler as describe_compiler
from gemmini.compatibility import (
    legacy_propose as legacy_propose,
    legacy_propose_page as legacy_propose_page,
)

name = "gemmini"
input_ir = "merlin.interface.v1"


def _implementation_identity():
    """Pin active OOT and shared selected-invocation owners, excluding archived SDK.

    This is a compiler source receipt, not complete environment attribution or
    independent implementation verification.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parent
    paths = [
        p
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py", ".json", ".yaml")
    ]
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    import importlib

    for module_name in (
        "merlin.compiler.backend.interface",
        "merlin.compiler.ir.interface_contract",
        "merlin.compiler.ir.readout",
        "merlin.compiler.dialects.interface",
        "merlin.compiler.lower.quant.requantization",
        "merlin.compiler.lower.quant.readout_match",
    ):
        module = importlib.import_module(module_name)
        digest.update(module_name.encode())
        digest.update(b"\0")
        digest.update(Path(module.__file__).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _pipeline_options(parameters):
    pipeline = parameters.get("gemmini.pipeline", "interface")
    if pipeline not in ("interface", "direct", "source", "primitive"):
        raise ValueError("gemmini.pipeline must be interface, direct, source or primitive")
    selected = {key: value for key, value in parameters.items() if key != "gemmini.pipeline"}
    if pipeline in ("interface", "source", "primitive"):
        if set(selected) - {"gemmini.llvm_bin"}:
            raise ValueError(
                "interface/source/primitive lowering accepts only gemmini.pipeline and optional gemmini.llvm_bin"
            )
        tools = selected.get("gemmini.llvm_bin")
        if tools is not None:
            from pathlib import Path

            if not isinstance(tools, str) or not Path(tools).is_absolute() or not Path(tools).is_dir():
                raise ValueError("gemmini.llvm_bin requires an explicit absolute LLVM tool directory")
    return pipeline, selected


def input_contract(request):
    """Select a boundary by explicit option, without inspecting source syntax."""
    return input_ir if _pipeline_options(request.options.parameters)[0] == "interface" else None


def discovery_identity():
    return _implementation_identity()


def _interface_recipe(source):
    from merlin.compiler.backend.interface import LoweringRecipe
    from gemmini.capabilities import INTERFACE_ARTIFACTS, INTERFACE_PIPELINE

    from merlin.compiler.ir.interface_contract import parse_interface
    from merlin.compiler.dialects.interface import CommitOp

    module = parse_interface(source.text)
    commits = [operation for operation in module.walk() if isinstance(operation, CommitOp)]
    if len(commits) != 1:
        raise ValueError("normal target recipe requires one complete canonical commit")
    readout = commits[0].readout is not None
    return LoweringRecipe(
        _implementation_identity(),
        INTERFACE_PIPELINE,
        (
            ("input_ir", input_ir),
            ("pattern", "interface.matmul-readout-commit" if readout else "interface.matmul-raw-commit"),
            (
                "numerics",
                "signed-i8 operands; zero/wrap i32; explicit exact readout"
                if readout
                else "signed-i8 operands; zero/wrap i32; raw-i32 commit",
            ),
            ("boundary", "complete function; ordered live tensor ports; all explicit readout constants consumed"),
            (
                "parameters",
                "original f32 SSA constants; derived i32 preload/table and per-channel store scales require complete-domain target proofs",
            ),
            ("resources", "selected target profile legality; no comparable complete-region cost model"),
        ),
        INTERFACE_ARTIFACTS,
        "logical_tensor_v1",
    )


def validate_interface(source):
    """Check actual target conversion legality without choosing source regions."""
    if source.kind != input_ir:
        raise ValueError("Gemmini normal lowering requires canonical Merlin Interface IR")
    from merlin.compiler.ir.interface_contract import parse_interface
    from gemmini.conversion.from_interface import admit_interface

    admit_interface(parse_interface(source.text))


def propose_interface(source, *, resource: str, memory_domain: str):
    """Offer target lowering for an already prepared Interface region.

    Shared Merlin planning binds this recipe to upstream nodes and live ports.
    The backend receives no upstream graph and does not discover source fusion.
    """
    if not resource or not memory_domain:
        raise ValueError("Interface proposals require explicit resource and memory domain")
    validate_interface(source)
    return (_interface_recipe(source),)


def validate(request) -> None:
    """Reject unsupported input boundaries or deployment promises."""
    expected = input_contract(request)
    if request.source.kind != (expected or "mlir"):
        raise ValueError("Gemmini normal input is canonical Interface IR; legacy routes accept explicit MLIR")
    options = request.options
    if options.system is not None or options.platform is not None or options.harts is not None:
        raise ValueError("Gemmini region emission does not build a system/platform image or schedule harts")
    pipeline, parameters = _pipeline_options(options.parameters)
    if pipeline == "interface":
        validate_interface(request.source)
    if pipeline == "direct" and parameters:
        from gemmini.emit.callable import selected_tools

        selected_tools(parameters)


def compile(request):
    """Lower admitted Interface IR; explicit legacy routes retain their own ABI."""
    return _compile(request)


def validate_selected(request, selected):
    """Bind the actual Interface recipe, or preserve an explicit legacy ticket."""
    validate(request)
    if input_contract(request) is None:
        from gemmini.compatibility import legacy_validate_selected

        return legacy_validate_selected(request, selected)
    selected.revalidate(request)
    if selected.recipe != _interface_recipe(request.source):
        raise ValueError("selected Interface implementation changed; rediscover before lowering")


def compile_selected(request, selected):
    from dataclasses import replace

    validate_selected(request, selected)
    result = _compile(request, selected=selected)
    validate_selected(request, selected)
    return replace(result, metadata={**result.metadata, "selected_lowering": selected.acknowledgment(request, result)})


def _compile(request, *, selected=None):
    from merlin.compiler.backend.interface import Artifact, Compilation

    validate(request)
    pipeline, parameters = _pipeline_options(request.options.parameters)
    if pipeline == "interface":
        from gemmini.pipelines import compile_interface

        return compile_interface(request.source, output=request.output, llvm_bin=parameters.get("gemmini.llvm_bin"))
    if pipeline in ("source", "primitive"):
        if selected is not None:
            raise ValueError("the selected logical-region recipe cannot be replaced with another source pipeline")
        from gemmini.conversion.typed import compile_typed

        if pipeline == "source":
            from dataclasses import replace
            from gemmini.conversion.from_source import convert_source
            from gemmini.frontend.input import parse_module

            target = convert_source(parse_module(request.source.text))
            result = compile_typed(target, output=request.output, llvm_bin=parameters.get("gemmini.llvm_bin"))
            return replace(
                result,
                source_sha256=request.source.sha256,
                metadata={
                    **result.metadata,
                    "source_pipeline": "gemmini.from-source.v1",
                    "original_source_sha256": request.source.sha256,
                },
            )
        return compile_typed(request.source.text, output=request.output, llvm_bin=parameters.get("gemmini.llvm_bin"))
    buffer = None
    if selected is not None:
        from gemmini.pipelines import _single_device_region

        buffer = _single_device_region(request.source.text)
        if buffer is None:
            raise ValueError("selected direct recipe no longer matches; explicit replanning required")
    from gemmini.api import compile_legacy_source

    product = compile_legacy_source(request.source.text, output=request.output, selected_buffer=buffer)
    extra, metadata = (), {}
    if parameters:
        from gemmini.emit.callable import materialize, selected_tools

        extra, admission = materialize(product, request.source.text, selected_tools(parameters))
        metadata = {"scope": "native_region_inputs", "c_call_admission": admission}
    return Compilation(
        directory=product.directory,
        backend="gemmini",
        source_sha256=hashlib.sha256(request.source.text.encode("utf-8")).hexdigest(),
        artifacts=(
            *(Artifact.from_file(path, kind="mlir", role="typed-region") for path in product.target_artifacts),
            Artifact.from_file(product.artifact, kind="llvm-dialect", role="region"),
            Artifact.from_file(product.commands, kind="json", role="command-plan"),
            Artifact.from_file(product.manifest, kind="json", role="provider-record"),
        )
        + extra,
        metadata={"scope": "compiled_region", "execution": "not_run", "qualification": "not_established", **metadata},
    )
