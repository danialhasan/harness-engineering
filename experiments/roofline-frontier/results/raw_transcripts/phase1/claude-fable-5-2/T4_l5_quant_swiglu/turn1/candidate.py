import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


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


if _HAS_TRITON:

    @triton.jit
    def _q8_swiglu_kernel(
        x_ptr,    # (M, K) bf16, row-major
        qg_ptr,   # (N, K) int8
        sg_ptr,   # (N, G) fp16
        qu_ptr,   # (N, K) int8
        su_ptr,   # (N, G) fp16
        out_ptr,  # (M, N) bf16
        M, N, K, G,
        stride_xm, stride_om,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,   # == quantization group size (one scale per K step)
        GROUP_M: tl.constexpr,
    ):
        # ---- L2-friendly grouped tile ordering --------------------------------
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_n = offs_n < N

        # x tile: [BLOCK_M, BLOCK_K]; weight tiles (transposed view): [BLOCK_K, BLOCK_N]
        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
        qg_ptrs = qg_ptr + offs_n[None, :] * K + offs_k[:, None]
        qu_ptrs = qu_ptr + offs_n[None, :] * K + offs_k[:, None]
        sg_ptrs = sg_ptr + offs_n * G
        su_ptrs = su_ptr + offs_n * G

        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        # One quantization group per iteration: the scale is a single vector over N.
        for kb in range(0, G):
            a = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)

            qg = tl.load(qg_ptrs, mask=mask_n[None, :], other=0)
            qu = tl.load(qu_ptrs, mask=mask_n[None, :], other=0)
            sg = tl.load(sg_ptrs, mask=mask_n, other=0.0).to(tl.float32)
            su = tl.load(su_ptrs, mask=mask_n, other=0.0).to(tl.float32)

            # On-the-fly dequantization (FP32 math, BF16 tensor-core operand).
            bg = (qg.to(tl.float32) * sg[None, :]).to(tl.bfloat16)
            bu = (qu.to(tl.float32) * su[None, :]).to(tl.bfloat16)

            # Both GEMMs share the same activation tile; FP32 accumulation.
            acc_g += tl.dot(a, bg)
            acc_u += tl.dot(a, bu)

            x_ptrs += BLOCK_K
            qg_ptrs += BLOCK_K
            qu_ptrs += BLOCK_K
            sg_ptrs += 1
            su_ptrs += 1

        # ---- fused SwiGLU epilogue in FP32 --------------------------------------
        sig = 1.0 / (1.0 + tl.exp(-acc_g))
        res = acc_g * sig * acc_u

        out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :]
        tl.store(out_ptrs, res.to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    """
    SwiGLU gate with group-wise INT8 weight-only quantization (FP16 scale per group).

    out = silu(x @ W_gate^T) * (x @ W_up^T),  W = q * scale (per group of input channels).

    A single fused Triton kernel streams the INT8 weights and FP16 scales directly,
    dequantizes each K-group tile in registers, runs both GEMMs on BF16 tensor cores
    with FP32 accumulation while sharing the activation tile, and applies silu(g) * u
    in the epilogue. No dense weight or intermediate activation is ever materialized,
    so peak memory is INT8 weights + scales + input + output.
    """

    def __init__(self, in_features, out_features, group_size):
        super(ModelNew, self).__init__()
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

    # Memory-lean safety path (CPU, missing Triton, or unsupported group size).
    def _forward_chunked(self, x2):
        N, K = self.w_gate_q.shape
        gs = self.group_size
        M = x2.shape[0]
        cdt = torch.bfloat16 if x2.is_cuda else torch.float32
        xc = x2 if x2.dtype == cdt else x2.to(cdt)
        out = torch.empty((M, N), device=x2.device, dtype=torch.bfloat16)
        rows = 256
        for n0 in range(0, N, rows):
            n1 = min(n0 + rows, N)
            r = n1 - n0
            wg = (self.w_gate_q[n0:n1].reshape(r, K // gs, gs).float()
                  * self.w_gate_scale[n0:n1].float().unsqueeze(-1)).reshape(r, K).to(cdt)
            wu = (self.w_up_q[n0:n1].reshape(r, K // gs, gs).float()
                  * self.w_up_scale[n0:n1].float().unsqueeze(-1)).reshape(r, K).to(cdt)
            out[:, n0:n1] = (F.silu(xc @ wg.t()) * (xc @ wu.t())).to(torch.bfloat16)
        return out

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): (batch_size, in_features), bfloat16.
        Returns:
            torch.Tensor: (batch_size, out_features), bfloat16.
        """
        N, K = self.w_gate_q.shape
        gs = self.group_size
        lead = x.shape[:-1]

        x2 = x.reshape(-1, K)
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        M = x2.shape[0]

        use_kernel = (
            _HAS_TRITON
            and x2.is_cuda
            and gs in (16, 32, 64, 128)
            and K % gs == 0
        )
        if not use_kernel:
            return self._forward_chunked(x2).reshape(*lead, N)

        out = torch.empty((M, N), device=x2.device, dtype=torch.bfloat16)
        if M == 0 or N == 0:
            return out.reshape(*lead, N)

        qg = self.w_gate_q if self.w_gate_q.is_contiguous() else self.w_gate_q.contiguous()
        qu = self.w_up_q if self.w_up_q.is_contiguous() else self.w_up_q.contiguous()
        sg = self.w_gate_scale if self.w_gate_scale.is_contiguous() else self.w_gate_scale.contiguous()
        su = self.w_up_scale if self.w_up_scale.is_contiguous() else self.w_up_scale.contiguous()
        G = K // gs

        # Tall tiles amortize the per-tile weight dequantization over more rows.
        BLOCK_N = 64
        if M >= 1024:
            BLOCK_M, num_warps = 256, 8
        elif M > 64:
            BLOCK_M, num_warps = 128, 4
        else:
            BLOCK_M, num_warps = 64, 4

        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _q8_swiglu_kernel[grid](
            x2, qg, sg, qu, su, out,
            M, N, K, G,
            x2.stride(0), out.stride(0),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=gs,
            GROUP_M=8,
            num_warps=num_warps,
            num_stages=3,
        )
        return out.reshape(*lead, N)


batch_size = 4096
in_features = 4096
out_features = 4096
group_size = 32


def get_inputs():
    return [torch.randn(batch_size, in_features).to(torch.bfloat16)]


def get_init_inputs():
    return [in_features, out_features, group_size]
