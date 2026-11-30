import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Quantization helpers (identical to the reference; used only at init time)
# ---------------------------------------------------------------------------
def quantize_group_int8(w, group_size):
    n, k = w.shape
    groups = w.view(n, k // group_size, group_size)
    scale = (groups.abs().amax(dim=-1) / 127.0).clamp_min(1e-8).to(torch.float16)
    q = torch.round(groups / scale.float().unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return q.view(n, k), scale


# ---------------------------------------------------------------------------
# Fused W8A16 dual-GEMM + SwiGLU kernel
#
# Computed in transposed form:  acc[n, m] = sum_k W[n, k] * x[m, k]
# so that the dequantized weight tile is the LHS (register) operand of the
# tensor-core MMA, and the BF16 activation tile is the shared-memory operand.
# Both GEMMs share each activation tile load. INT8 weights are dequantized
# tile-by-tile in registers (q * scale in fp32 -> bf16, bit-identical to the
# reference dequant), so no dense weight is ever materialized.
# BLOCK_K divides the quantization group, so each K-step needs exactly one
# scale per output row (a BLOCK_N vector), no per-element gather.
# ---------------------------------------------------------------------------
def _configs():
    cfgs = []
    for bm, bn, warps, stages in [
        (128, 128, 8, 3),
        (128, 128, 8, 4),
        (128, 128, 8, 5),
        (256, 64, 8, 4),
        (64, 256, 8, 4),
        (128, 64, 4, 4),
        (128, 64, 4, 5),
        (64, 128, 4, 5),
        (32, 128, 4, 5),
        (16, 128, 4, 5),
    ]:
        cfgs.append(
            triton.Config(
                {"BLOCK_M": bm, "BLOCK_N": bn, "GROUP_SIZE_M": 8},
                num_warps=warps,
                num_stages=stages,
            )
        )
    return cfgs


@triton.autotune(configs=_configs(), key=["M", "N", "K"])
@triton.jit
def _w8_swiglu_kernel(
    x_ptr, qg_ptr, sg_ptr, qu_ptr, su_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_qgn, stride_qgk, stride_sgn, stride_sgk,
    stride_qun, stride_quk, stride_sun, stride_suk,
    stride_om, stride_on,
    GROUP: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    # Grouped tile ordering for L2 reuse.
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # Wrap out-of-range rows for loads (results discarded by the masked store),
    # keeping the inner loop free of masks. K is always a multiple of BLOCK_K.
    rm = (offs_m % M).to(tl.int64)
    rn = (offs_n % N).to(tl.int64)

    xt_ptrs = x_ptr + rm[None, :] * stride_xm + offs_k[:, None] * stride_xk      # (BK, BM)
    qg_ptrs = qg_ptr + rn[:, None] * stride_qgn + offs_k[None, :] * stride_qgk   # (BN, BK)
    qu_ptrs = qu_ptr + rn[:, None] * stride_qun + offs_k[None, :] * stride_quk   # (BN, BK)
    sg_ptrs = sg_ptr + rn * stride_sgn                                            # (BN,)
    su_ptrs = su_ptr + rn * stride_sun                                            # (BN,)

    acc_g = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)

    num_k = tl.cdiv(K, BLOCK_K)
    for k in range(0, num_k):
        g_idx = (k * BLOCK_K) // GROUP
        xt = tl.load(xt_ptrs)
        qg = tl.load(qg_ptrs)
        qu = tl.load(qu_ptrs)
        sg = tl.load(sg_ptrs + g_idx * stride_sgk).to(tl.float32)
        su = tl.load(su_ptrs + g_idx * stride_suk).to(tl.float32)

        wg = (qg.to(tl.float32) * sg[:, None]).to(tl.bfloat16)
        wu = (qu.to(tl.float32) * su[:, None]).to(tl.bfloat16)

        acc_g = tl.dot(wg, xt, acc_g)
        acc_u = tl.dot(wu, xt, acc_u)

        xt_ptrs += BLOCK_K * stride_xk
        qg_ptrs += BLOCK_K * stride_qgk
        qu_ptrs += BLOCK_K * stride_quk

    # Fused SwiGLU epilogue in fp32.
    res = acc_g * tl.sigmoid(acc_g) * acc_u           # (BN, BM)
    res = tl.trans(res.to(tl.bfloat16))               # (BM, BN)

    om = offs_m.to(tl.int64)
    on = offs_n.to(tl.int64)
    out_ptrs = out_ptr + om[:, None] * stride_om + on[None, :] * stride_on
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, res, mask=mask)


def _pick_block_k(group_size):
    if group_size % 16 != 0:
        raise NotImplementedError("group_size must be a multiple of 16 for the Triton path")
    bk = 16
    while bk * 2 <= 128 and group_size % (bk * 2) == 0:
        bk *= 2
    return bk


class ModelNew(nn.Module):
    """
    Fused INT8 weight-only (group-wise FP16 scales) SwiGLU:
        out = silu(x @ W_gate^T) * (x @ W_up^T)
    Single Triton kernel: in-register dequant, dual tensor-core GEMM sharing the
    activation tile, fused SiLU*mul epilogue. No dense weight materialization.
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
        self._block_k = _pick_block_k(group_size)

    def forward(self, x):
        orig_shape = x.shape
        K = orig_shape[-1]
        N = self.w_gate_q.shape[0]
        x2 = x.reshape(-1, K)
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        M = x2.shape[0]

        out = torch.empty((M, N), device=x2.device, dtype=torch.bfloat16)
        if M == 0:
            return out.reshape(*orig_shape[:-1], N)

        qg, sg = self.w_gate_q, self.w_gate_scale
        qu, su = self.w_up_q, self.w_up_scale

        grid = lambda META: (
            triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
        )
        _w8_swiglu_kernel[grid](
            x2, qg, sg, qu, su, out,
            M, N, K,
            x2.stride(0), x2.stride(1),
            qg.stride(0), qg.stride(1), sg.stride(0), sg.stride(1),
            qu.stride(0), qu.stride(1), su.stride(0), su.stride(1),
            out.stride(0), out.stride(1),
            GROUP=self.group_size,
            BLOCK_K=self._block_k,
        )
        return out.reshape(*orig_shape[:-1], N)


batch_size = 4096
in_features = 4096
out_features = 4096
group_size = 32


def get_inputs():
    return [torch.randn(batch_size, in_features).to(torch.bfloat16)]


def get_init_inputs():
    return [in_features, out_features, group_size]
