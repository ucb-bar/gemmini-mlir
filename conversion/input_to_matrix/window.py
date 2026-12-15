"""Realize a checked direct convolution window and its Gemmini ABI."""

from xdsl.dialects import builtin, tensor
from xdsl.dialects.linalg.ops import TransposeOp
from xdsl.rewriter import InsertPoint, Rewriter

from merlin.compiler.discovery import convolution_window
from merlin.compiler.discovery.convolution_epilogue import epilogue as find_epilogue
from merlin.compiler.interface import CONV2D, op_name
from merlin.compiler.interface.window import decode


def match(dispatch):
    if "body" in dispatch.attributes:
        from merlin.compiler.interface import structured

        return structured.window(dispatch) if "window" in dispatch.attributes else None
    if len(dispatch.operands) in (2, 3) and len(dispatch.results) == 1:
        compute = dispatch.regions[0].block.first_op
        if op_name(compute) == CONV2D:
            return decode(compute, dispatch.operands)
        # Compatibility for saved interfaces whose convolution was a dot.
        if len(dispatch.operands) == 2:
            return convolution_window.match(*dispatch.operands, dispatch.results[0])
    return None


def epilogue(conv, dispatch):
    return find_epilogue(conv, dispatch.results[0])


def operands(conv, dispatch, transposes):
    def adapt(value, permutation):
        if permutation is None:
            return value
        key = value, permutation
        if key not in transposes:
            transposes[key] = _transpose(value, permutation, dispatch)
        return transposes[key]

    return adapt(conv.image, conv.image_permutation), adapt(conv.weights, conv.weight_permutation)


def restore(values):
    """The direct window writes spatial rows by channels; the dot expects its transpose."""
    value, = values
    typ = builtin.TensorType(value.type.element_type, value.type.get_shape()[::-1])
    empty = tensor.EmptyOp([], typ)
    transpose = TransposeOp(value, empty.tensor, builtin.DenseArrayBase.from_list(builtin.i64, (1, 0)))
    return [empty, transpose], list(transpose.results)


def _transpose(value, permutation, before):
    shape = tuple(value.type.get_shape()[i] for i in permutation)
    empty = tensor.EmptyOp([], builtin.TensorType(value.type.element_type, shape))
    op = TransposeOp(value, empty.tensor, builtin.DenseArrayBase.from_list(builtin.i64, permutation))
    Rewriter.insert_op([empty, op], InsertPoint.before(before))
    return op.results[0]
