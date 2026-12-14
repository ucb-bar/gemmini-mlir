"""Realize a checked direct convolution window and its Gemmini ABI."""

from dataclasses import dataclass

from xdsl.dialects import builtin, tensor
from xdsl.dialects.linalg.ops import GenericOp, TransposeOp
from xdsl.ir.affine import AffineExpr, AffineMap
from xdsl.ir import SSAValue
from xdsl.rewriter import InsertPoint, Rewriter

from merlin.compiler.discovery import convolution_window
from merlin.compiler.discovery.contraction import _elementwise_term, _saturating_integer_exit
from merlin.compiler.discovery.convolution_window import reshape_source, transpose_source


def match(dispatch):
    if len(dispatch.operands) == 2 and len(dispatch.results) == 1:
        return convolution_window.match(*dispatch.operands, dispatch.results[0])
    return None


@dataclass(frozen=True)
class Epilogue:
    root: GenericOp
    bias: SSAValue


def operands(conv, dispatch, transposes):
    def adapt(value, permutation):
        if permutation is None:
            return value
        key = value, permutation
        if key not in transposes:
            transposes[key] = _transpose(value, permutation, dispatch)
        return transposes[key]

    return adapt(conv.image, conv.image_permutation), adapt(conv.weights, conv.weight_permutation)


def _consumer(value, name):
    uses = list(value.uses)
    if len(uses) == 1 and uses[0].operation.name == name:
        return uses[0].operation
    return None


def _reshape_consumer(value, shape):
    collapse = _consumer(value, "tensor.collapse_shape")
    if collapse is not None:
        expand = _consumer(collapse.results[0], "tensor.expand_shape")
        if expand is not None and expand.results[0].type.get_shape() == shape:
            if reshape_source(expand.results[0], value.type.get_shape()) is value:
                return expand.results[0]
    return None


def epilogue(conv, dispatch):
    """Fuse the single-use modular channel bias and exact signed-byte clamp."""
    if not conv.transpose_output:
        return None
    batch = conv.window.input_shape[0]
    channels = conv.filters
    oh, ow = conv.window.output_spatial
    view = _reshape_consumer(dispatch.results[0], (channels, batch, oh, ow))
    if view is None:
        # With a singleton batch, this view has the same row-major layout
        # without the transpose of the channel and batch axes.
        if batch != 1:
            return None
        nchw = _reshape_consumer(dispatch.results[0], (batch, channels, oh, ow))
        if nchw is None:
            return None
    else:
        transpose = _consumer(view, "linalg.transpose")
        if transpose is None or transpose_source(transpose.results[0], (1, 0, 2, 3)) is not view:
            return None
        nchw = transpose.results[0]
    bias_op = _consumer(nchw, "linalg.generic")
    if (bias_op is None or len(bias_op.inputs) != 2 or bias_op.inputs[0] is not nchw
            or len(bias_op.results) != 1 or bias_op.results[0].type != nchw.type
            or [it.data.value for it in bias_op.iterator_types] != ["parallel"] * 4):
        return None
    bias = bias_op.inputs[1]
    identity = AffineMap.identity(4)
    column = AffineMap(4, 0, (AffineExpr.dimension(1),))
    if (bias.type.get_shape() != (channels,) or bias.type.element_type != builtin.i32
            or [attr.data for attr in bias_op.indexing_maps] != [identity, column, identity]):
        return None
    block = bias_op.body.block
    if len(block.ops) != 2:
        return None
    add, end = block.ops
    if (add.name != "arith.addi" or add.overflow_flags.data
            or set(add.operands) != set(block.args[:2]) or end.name != "linalg.yield"
            or list(end.operands) != list(add.results)):
        return None
    transpose = _consumer(bias_op.results[0], "linalg.transpose")
    if transpose is None or transpose_source(transpose.results[0], (0, 2, 3, 1)) is not bias_op.results[0]:
        return None
    short = _reshape_consumer(transpose.results[0], (batch * oh * ow, channels))
    if short is None:
        return None
    narrow = _consumer(short, "linalg.generic")
    if narrow is None:
        return None
    acc = ("arg", "i32")
    term = _elementwise_term(narrow, short, acc)
    return Epilogue(narrow, bias) if term is not None and _saturating_integer_exit(term, acc, 8) else None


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
