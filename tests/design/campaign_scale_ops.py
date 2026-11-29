"""Select PyTorch forwards from the frozen capsule's declared operation."""

import torch
from campaign_core import IntegerLayer
from campaign_fused import FusedCapsule, mm, narrow
from campaign_scale_regions import REGIONS


class CapsuleModule(torch.nn.Module):
    def __init__(self, capsule, source_sha):
        super().__init__()
        self.op = capsule["operation"]["op"]
        self.attrs = capsule["operation"]["attributes"]
        self.names = tuple(spec["name"] for spec in capsule["inputs"])
        self.region = REGIONS.get(source_sha)
        self.layer = None
        if self.op in {
            "component_program",
            "residual_seam",
            "sibling_feed",
        } or "maxpool" in self.attrs.get("epilogue", ()):
            self.layer = FusedCapsule(capsule)
        elif self.op in {"conv2d", "matmul", "fused_matmul_bias"}:
            # The fused-bias capsule declares a matmul with a bias_add commit.
            operation = (
                {**capsule["operation"], "op": "matmul"}
                if self.op == "fused_matmul_bias"
                else capsule["operation"]
            )
            self.layer = IntegerLayer({**capsule, "operation": operation})

    def forward(self, *args):
        if self.layer is not None:
            return tuple(self.layer(*args).values())
        if self.op == "model" and self.region is not None:
            return self.region(*args)
        env = dict(zip(self.names, args, strict=True))
        a = self.attrs
        if self.op == "bias_add":
            return (env[a["src"]] + env[a["bias"]],)
        if self.op == "host_island_seam":
            hidden = narrow(mm(env[a["lhs"]], env[a["weight0"]]))
            if a["host_transform"] == "xor_low_bit":
                hidden = torch.bitwise_xor(
                    hidden, torch.full_like(hidden, a["xor_mask"])
                )
            elif a["host_transform"] != "none":
                raise ValueError(f"Unknown host map {a['host_transform']}")
            return (mm(hidden, env[a["weight1"]]),)
        raise ValueError(f"Unsupported operation {self.op}")
