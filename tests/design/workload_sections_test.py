import numpy as np
import pytest
from workload_sections import cast_reader, grade

from merlin.verification import reference


def test_site_requires_a_direct_signed_cast_and_checks_parent_results(tmp_path):
    lhs = np.array([[-128, 127], [-2, 3]], dtype=np.int8)
    rhs = np.array([[2, -1], [1, 2]], dtype=np.int8)
    product = np.array([[-129, 382], [-1, 8]], dtype=np.int32)
    cast = product.astype(np.float32)
    path = tmp_path / "tensors.npz"
    np.savez(path, lhs=lhs, rhs=rhs, product=product, cast=cast)
    result = grade(tmp_path)
    module = reference.parse(result.mlir_text)
    dot, consumer = [op for op in module.walk() if op.name == "linalg.generic"]
    assert cast_reader(dot, consumer)
    assert not cast_reader(dot, dot)
    unsigned = reference.parse(result.mlir_text.replace("arith.sitofp", "arith.uitofp"))
    dot, consumer = [op for op in unsigned.walk() if op.name == "linalg.generic"]
    assert not cast_reader(dot, consumer)
    cast[0, 0] += 1
    np.savez(path, lhs=lhs, rhs=rhs, product=product, cast=cast)
    with pytest.raises(AssertionError):
        grade(tmp_path)
