"""Gemmini target backend using one installed Merlin compiler."""

from gemmini.api import Compilation, DirectCompilation, compile_legacy_source, compile_source

__all__ = ["Compilation", "DirectCompilation", "compile_source", "compile_legacy_source"]
