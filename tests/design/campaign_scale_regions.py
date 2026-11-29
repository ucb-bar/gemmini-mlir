"""PyTorch equivalents of four frozen positional linalg region fixtures."""

import torch
from torch.nn import functional as F


def resnet_region(lhs, rhs, initial, bias, scale, projection):
    value = (lhs.int() @ rhs.int() + initial).float()
    value = value.reshape(1, 112, 112, 64).permute(0, 3, 1, 2)
    pooled = F.max_pool2d(torch.relu((value + bias.view(1, -1, 1, 1)) * scale), 3, 2, 1)
    inverse = torch.tensor(0.309646964, dtype=torch.float32).reciprocal()
    codes = (pooled * inverse).round().clamp(-128, 127).to(torch.int8)
    columns = codes.permute(0, 2, 3, 1).reshape(-1, 64)
    return codes, columns.int() @ projection.reshape(64, 64).T.int()


def grouped_cache_region(
    lhs,
    rhs,
    initial,
    gain,
    value_input,
    weight,
    value_gain,
    cosine,
    sine,
    query,
    key_scale,
    query_scale,
):
    def heads(x):
        return x.reshape(1, 32, 4, 64).transpose(1, 2)

    def rotate(x):
        return x * cosine.unsqueeze(1) + torch.cat(
            (-x[..., 32:], x[..., :32]), -1
        ) * sine.unsqueeze(1)

    def quantize(x, scale):
        return (x / scale).round().clamp(-127, 127).to(torch.int8)

    keys = heads((lhs.int() @ rhs.int() + initial).float() * gain)
    values = heads(
        (value_input.reshape(32, -1).int() @ weight.T.int()).float() * value_gain
    )
    key_cache = F.pad(rotate(keys), (0, 0, 0, 32))
    value_cache = F.pad(values, (0, 0, 0, 32))
    shared_keys = key_cache.repeat_interleave(8, dim=1).transpose(-2, -1)
    shared_values = value_cache.repeat_interleave(8, dim=1)
    q = quantize(rotate(query), query_scale).squeeze(0)
    k = quantize(shared_keys, key_scale).squeeze(0)
    return (
        key_cache,
        value_cache,
        torch.tensor(32),
        shared_values,
        q,
        k,
        q[0].int() @ k[0].int(),
    )


def bias_scale_relu(bias, x, scale):
    return (torch.relu((x + bias.view(1, -1, 1, 1)) * scale),)


def dequant_scale(accumulator):
    return (accumulator.float() * 1.0 * 1.0,)


# These examples transcribe the selected MLIR regions, which have no operation-level
# capsule contract. Match source bytes so another region cannot select this witness.
REGIONS = {
    "21f80dbbfb6fe1047d1c432aa145369713c4a56a2b67c9971b1e1fd94829474c": resnet_region,
    "1108b0d9510685864b7bef815a0e27f366412f6ae505224d9aeb0375c900a98d": grouped_cache_region,
    "3fb2edbda492090998f5ac2432e49a8ef7d2593488bc0c0e9e023b35336787c5": bias_scale_relu,
    "bdf6b1621d4d261d611498fab6466fad88e9a5d904e59d049759a298431d3fd5": dequant_scale,
}
