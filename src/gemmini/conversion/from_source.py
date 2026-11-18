"""Compatibility source entry: shared Merlin conversion, then target lowering.

Upstream matching, numerical recognition and complete source coverage belong to
Merlin. The target consumes only the resulting canonical Interface IR.
"""

from __future__ import annotations

from dataclasses import dataclass

from xdsl.context import Context
from xdsl.dialects.builtin import ModuleOp
from xdsl.passes import ModulePass

from gemmini.conversion.from_interface import BOUNDARY_ATTRIBUTE as BOUNDARY_ATTRIBUTE
from gemmini.conversion.from_interface import InterfaceConversionError, _replace_module, convert_interface


class SourceConversionError(InterfaceConversionError):
    """The explicit compatibility source route has no admitted conversion."""


def convert_source(module: ModuleOp, *, function: str | None = None) -> ModuleOp:
    from merlin.compiler.lower.interface import InterfaceConversionError as SourceAdmissionError
    from merlin.compiler.lower.interface import to_interface

    try:
        interface_module = to_interface(module, function=function)
        return convert_interface(interface_module, function=function)
    except (SourceAdmissionError, InterfaceConversionError) as error:
        raise SourceConversionError(str(error)) from error


@dataclass(frozen=True)
class FromSourcePass(ModulePass):
    """Retain the source spelling while delegating its actual shared conversion."""

    name = "gemmini-from-source"
    function: str | None = None

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        _replace_module(op, convert_source(op, function=self.function))
