import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_P": 64}, num_warps=2, num_stages=1),
        triton.Config({"BLOCK_P": 64}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_P": 64}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_P": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_P": 32}, num_warps=2, num_stages=1),
        triton.Config({"BLOCK_P": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_P": 16}, num_warps=2, num_stages=1),
    ],
    key=["T", "H", "P", "N"],
)
@triton.jit
def _mamba2_ssd_recurrence_kernel(
    x_ptr,
    a_ptr,
    b_ptr,
    c_ptr,
    init_ptr,
    y_ptr,
    T,
    H,
    P,
    N,
    stride_xb,
    stride_xt,
    stride_xh,
    stride_xp,
    stride_ab,
    stride_at,
    stride_ah,
    stride_bb,
    stride_bt,
    stride_bh,
    stride_bn,
    stride_cb,
    stride_ct,
    stride_ch,
    stride_cn,
    stride_ib,
    stride_ih,
    stride_ip,
    stride_in,
    stride_yb,
    stride_yt,
    stride_yh,
    stride_yp,
    HAS_INIT_STATE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_p = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    p_mask = offs_p < P
    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    b64 = b.to(tl.int64)
    h64 = h.to(tl.int64)

    x_ptr_t = x_ptr + b64 * stride_xb + h64 * stride_xh + offs_p.to(tl.int64) * stride_xp
    y_ptr_t = y_ptr + b64 * stride_yb + h64 * stride_yh + offs_p.to(tl.int64) * stride_yp
    a_ptr_t = a_ptr + b64 * stride_ab + h64 * stride_ah
    b_ptr_t = b_ptr + b64 * stride_bb + h64 * stride_bh + offs_n.to(tl.int64) * stride_bn
    c_ptr_t = c_ptr + b64 * stride_cb + h64 * stride_ch + offs_n.to(tl.int64) * stride_cn

    if HAS_INIT_STATE:
        init_ptrs = (
            init_ptr
            + b64 * stride_ib
            + h64 * stride_ih
            + offs_p[:, None].to(tl.int64) * stride_ip
            + offs_n[None, :].to(tl.int64) * stride_in
        )
        state = tl.load(init_ptrs, mask=p_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
    else:
        state = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)

    for t in range(0, T):
        a_t = tl.load(a_ptr_t).to(tl.float32)
        decay = tl.exp(a_t)
        x_t = tl.load(x_ptr_t, mask=p_mask, other=0.0).to(tl.float32)
        b_t = tl.load(b_ptr_t, mask=n_mask, other=0.0).to(tl.float32)
        c_t = tl.load(c_ptr_t, mask=n_mask, other=0.0).to(tl.float32)

        state = state * decay + x_t[:, None] * b_t[None, :]
        y_t = tl.sum(state * c_t[None, :], axis=1)
        tl.store(y_ptr_t, y_t, mask=p_mask)

        a_ptr_t += stride_at
        x_ptr_t += stride_xt
        b_ptr_t += stride_bt
        c_ptr_t += stride_ct
        y_ptr_t += stride_yt


class ModelNew(nn.Module):
    """
    Single-pass register-resident State Space Duality recurrence kernel.
    Exploits the exact algebraic equivalence between Mamba-2 chunked SSD and the
    linear recurrence H_t = exp(A_t) * H_{t-1} + X_t * B_t^T, Y_t = H_t @ C_t,
    eliminating all intermediate chunk/einsum HBM traffic and keeping the full
    (d_head, d_state) state strictly in registers in full IEEE FP32.
    """

    def __init__(self, batch_size, seq_length, n_heads, d_head, d_state, block_len=64):
        super(ModelNew, self).__init__()

        assert seq_length % block_len == 0, "Sequence length must be divisible by block length"

        self.batch_size = batch_size
        self.seq_length = seq_length
        self.n_heads = n_heads
        self.d_head = d_head
        self.d_state = d_state
        self.block_len = block_len

        self.A = nn.Parameter(torch.randn(batch_size, seq_length, n_heads))
        self.B = nn.Parameter(torch.randn(batch_size, seq_length, n_heads, d_state))
        self.C = nn.Parameter(torch.randn(batch_size, seq_length, n_heads, d_state))

    def forward(self, X, initial_states=None):
        B_sz, T, H, P = X.shape
        N = self.B.shape[-1]

        if B_sz == 0 or T == 0:
            return torch.empty((B_sz, T, H, P), device=X.device, dtype=torch.float32)

        if X.stride(-1) != 1:
            X = X.contiguous()

        A = self.A
        B_param = self.B
        C_param = self.C
        if B_param.stride(-1) != 1:
            B_param = B_param.contiguous()
        if C_param.stride(-1) != 1:
            C_param = C_param.contiguous()

        Y = torch.empty((B_sz, T, H, P), device=X.device, dtype=torch.float32)

        has_init = initial_states is not None
        if has_init:
            init = initial_states[:, 0] if initial_states.ndim == 5 else initial_states
            stride_ib, stride_ih, stride_ip, stride_in = (
                init.stride(0),
                init.stride(1),
                init.stride(2),
                init.stride(3),
            )
        else:
            init = X
            stride_ib = stride_ih = stride_ip = stride_in = 0

        block_n = triton.next_power_of_2(N)
        grid = lambda meta: (B_sz * H, triton.cdiv(P, meta["BLOCK_P"]))

        _mamba2_ssd_recurrence_kernel[grid](
            X,
            A,
            B_param,
            C_param,
            init,
            Y,
            T,
            H,
            P,
            N,
            X.stride(0),
            X.stride(1),
            X.stride(2),
            X.stride(3),
            A.stride(0),
            A.stride(1),
            A.stride(2),
            B_param.stride(0),
            B_param.stride(1),
            B_param.stride(2),
            B_param.stride(3),
            C_param.stride(0),
            C_param.stride(1),
            C_param.stride(2),
            C_param.stride(3),
            stride_ib,
            stride_ih,
            stride_ip,
            stride_in,
            Y.stride(0),
            Y.stride(1),
            Y.stride(2),
            Y.stride(3),
            HAS_INIT_STATE=has_init,
            BLOCK_N=block_n,
        )
        return Y
