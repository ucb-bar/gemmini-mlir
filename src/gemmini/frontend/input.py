"""Admit the preserved interface grammar through Merlin's shared parser."""

from __future__ import annotations
from xdsl.dialects.llvm import LLVM
from merlin.compiler.frontend.linalg_mlir import make_context, parse_mlir_text
from gemmini.frontend.interface import GRAMMAR_VERSION, MERLIN_IFACE


class GrammarError(ValueError):
    """The selected source names an unsupported interface grammar."""


def context():
    ctx = make_context()
    ctx.load_dialect(MERLIN_IFACE)
    ctx.load_dialect(LLVM)
    from gemmini.dialect import GEMMINI

    ctx.load_dialect(GEMMINI)
    return ctx


def parse_module(text):
    module = parse_mlir_text(text, ctx=context())
    module.verify()
    attr = module.attributes.get("merlin_iface.version")
    if attr is not None and getattr(attr, "data", None) != GRAMMAR_VERSION:
        raise GrammarError(f"unsupported merlin_iface version {getattr(attr, 'data', None)!r}")
    return module


def is_merlin_iface(module):
    return "merlin_iface.version" in module.attributes
