"""Public Merlin compilation plus an explicit historical direct-source adapter.

The archived compiler.py and its embedded library remain reproducible separately.
This installed entry never changes sys.path or silently selects the frozen SDK.
It emits LLVM dialect and a command plan, not a linked or executed image.
"""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from merlin.compiler.backend.interface import Compilation as Compilation


@dataclass(frozen=True)
class DirectCompilation:
    directory: Path
    artifact: Path
    commands: Path
    manifest: Path
    target_artifacts: tuple[Path, ...] = ()


def compile_legacy_source(source: str, *, output: str | Path, selected_buffer: dict | None = None) -> DirectCompilation:
    """Compile exact source text into a fresh directory without historical cache reuse.

    The old cache includes the embedded SDK. An installed SDK is external to
    that tree, so reuse stays disabled until its complete dependency identity
    is admitted. Numerical, ABI and scheduling checks in the backend still run.
    """
    if not isinstance(source, str) or not source.strip():
        raise ValueError("compilation requires nonempty source text")
    directory = Path(output).resolve()
    if directory.exists():
        raise FileExistsError(f"compilation requires a fresh output directory: {directory}")
    # Resolve required components before publishing any files. Importing the
    # public API itself does not require a compiler or solver installation.
    import z3  # noqa: F401 - check the optional solver before publishing any files

    import merlin

    from gemmini.pipelines import _compile

    directory.mkdir(parents=True)
    try:
        command_buffer, artifact_text = _compile(source, directory, selected_buffer=selected_buffer)
        if command_buffer.get("declined"):
            raise ValueError(f"backend declined the source: {command_buffer['declined']}")
        artifact = directory / "module.mlir"
        commands = directory / "commands.json"
        artifact.write_text(artifact_text, encoding="utf-8")
        commands.write_text(json.dumps(command_buffer, indent=2) + "\n", encoding="utf-8")
        target_artifacts = tuple(sorted(directory.rglob("*.gemmini.mlir")))
        manifest = directory / "gemmini.json"
        packages = {}
        for distribution in ("gemmini-mlir", "merlin", "xdsl", "z3-solver"):
            try:
                packages[distribution] = version(distribution)
            except PackageNotFoundError:
                packages[distribution] = None
        products = [
            {"path": path.name, "kind": kind, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path, kind in ((artifact, "llvm-dialect"), (commands, "command-plan"))
        ]
        products.extend(
            {
                "path": path.relative_to(directory).as_posix(),
                "kind": "gemmini-dialect",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in target_artifacts
        )
        manifest.write_text(
            json.dumps(
                {
                    "schema": "gemmini.compilation.v1",
                    "status": "compiled",
                    "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
                    "artifacts": products,
                    "shared_library": {"module": "merlin", "source": str(Path(merlin.__file__).resolve())},
                    "toolchain": {
                        "python": platform.python_version(),
                        "packages": packages,
                        "complete_dependency_identity": False,
                    },
                    "execution": "not_run",
                    "qualification": "not_established",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return DirectCompilation(directory, artifact, commands, manifest, target_artifacts)
    except Exception as exc:
        (directory / "failure.json").write_text(
            json.dumps(
                {
                    "status": "failed",
                    "type": type(exc).__name__,
                    "reason": str(exc),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        raise


def compile_source(source: str, *, output: str | Path, options=None) -> Compilation:
    """Compile through Merlin's upstream-to-Interface preparation and this backend.

    This convenience call returns Merlin's Compilation. Select an explicit legacy
    pipeline in CompileOptions only when reproducing its historical source route.
    """
    from merlin.api import compile
    from gemmini import backend

    return compile(source, backend=backend, output=output, options=options)
