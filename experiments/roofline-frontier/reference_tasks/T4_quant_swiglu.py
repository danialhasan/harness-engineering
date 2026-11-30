import torch
import torch.nn as nn
import torch.nn.functional as F


def quantize_group_int8(w, group_size):
    """Symmetric per-group INT8 quantization along the input dimension.

    w: (out_features, in_features) float32.
    Returns q (int8, same shape) and scale (float16, (out_features, in_features // group_size)).
    """
    n, k = w.shape
    groups = w.view(n, k // group_size, group_size)
    scale = (groups.abs().amax(dim=-1) / 127.0).clamp_min(1e-8).to(torch.float16)
    q = torch.round(groups / scale.float().unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return q.view(n, k), scale


def dequantize_group_int8(q, scale, group_size):
    """Inverse of quantize_group_int8, computed in float32."""
    n, k = q.shape
    w = q.view(n, k // group_size, group_size).to(torch.float32) * scale.to(torch.float32).unsqueeze(-1)
    return w.view(n, k)


class Model(nn.Module):
    """
    SwiGLU feed-forward gate with INT8 weight-only quantization (group size 32, float16 scales).

    out = silu(x @ W_gate^T) * (x @ W_up^T), where W = q * scale per group of 32 input channels.
    This reference dequantizes both weight matrices to dense BF16 on every call.
    """
    def __init__(self, in_features, out_features, group_size):
        super(Model, self).__init__()
        assert in_features % group_size == 0
        self.group_size = group_size
        w_gate = torch.randn(out_features, in_features) * 0.02
        w_up = torch.randn(out_features, in_features) * 0.02
        q_gate, s_gate = quantize_group_int8(w_gate, group_size)
        q_up, s_up = quantize_group_int8(w_up, group_size)
        self.register_buffer("w_gate_q", q_gate)
        self.register_buffer("w_gate_scale", s_gate)
        self.register_buffer("w_up_q", q_up)
        self.register_buffer("w_up_scale", s_up)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): (batch_size, in_features), bfloat16.
        Returns:
            torch.Tensor: (batch_size, out_features), bfloat16.
        """
        w_gate = dequantize_group_int8(self.w_gate_q, self.w_gate_scale, self.group_size).to(x.dtype)
        w_up = dequantize_group_int8(self.w_up_q, self.w_up_scale, self.group_size).to(x.dtype)
        return F.silu(x @ w_gate.t()) * (x @ w_up.t())


batch_size = 4096
in_features = 4096
out_features = 4096
group_size = 32


def get_inputs():
    return [torch.randn(batch_size, in_features).to(torch.bfloat16)]


def get_init_inputs():
    return [in_features, out_features, group_size]
