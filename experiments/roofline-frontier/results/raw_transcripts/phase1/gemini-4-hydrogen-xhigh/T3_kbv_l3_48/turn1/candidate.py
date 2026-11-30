import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4),
        triton.Config({}, num_warps=8),
    ],
    key=["L_len", "P_dim", "N_dim"],
)
@triton.jit
def _mamba2_ssd_kernel(
    x_ptr,
    a_ptr,
    b_ptr,
    c_ptr,
    init_ptr,
    y_ptr,
    stride_xb,
    stride_xt,
    stride_xh,
    stride_xp: tl.constexpr,
    stride_ab,
    stride_at,
    stride_ah,
    stride_bb,
    stride_bt,
    stride_bh,
    stride_bn: tl.constexpr,
    stride_cb,
    stride_ct,
    stride_ch,
    stride_cn: tl.constexpr,
    stride_ib,
    stride_ih,
    stride_ip,
    stride_in: tl.constexpr,
    stride_yb,
    stride_yt,
    stride_yh,
    stride_yp: tl.constexpr,
    H,
    num_chunks,
    L_len: tl.constexpr,
    P_dim: tl.constexpr,
    N_dim: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_INIT: tl.constexpr,
):
    pid = tl.program_id(0)
    b_idx = (pid // H).to(tl.int64)
    h_idx = (pid % H).to(tl.int64)

    offs_l = tl.arange(0, BLOCK_L)
    offs_p = tl.arange(0, BLOCK_P)
    offs_n = tl.arange(0, BLOCK_N)

    l_mask = offs_l < L_len
    p_mask = offs_p < P_dim
    n_mask = offs_n < N_dim
    causal_mask = (offs_l[:, None] >= offs_l[None, :]) & l_mask[:, None] & l_mask[None, :]

    x_bh = x_ptr + b_idx * stride_xb + h_idx * stride_xh
    a_bh = a_ptr + b_idx * stride_ab + h_idx * stride_ah
    b_bh = b_ptr + b_idx * stride_bb + h_idx * stride_bh
    c_bh = c_ptr + b_idx * stride_cb + h_idx * stride_ch
    y_bh = y_ptr + b_idx * stride_yb + h_idx * stride_yh

    if HAS_INIT:
        init_ptrs = (
            init_ptr
            + b_idx * stride_ib
            + h_idx * stride_ih
            + offs_p[:, None].to(tl.int64) * stride_ip
            + offs_n[None, :].to(tl.int64) * stride_in
        )
        running_state = tl.load(init_ptrs, mask=p_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
    else:
        running_state = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)

    for c in range(0, num_chunks):
        t_offs = (c * L_len + offs_l).to(tl.int64)

        a_c = tl.load(a_bh + t_offs * stride_at, mask=l_mask, other=0.0).to(tl.float32)
        a_cumsum = tl.cumsum(a_c, axis=0)

        b_c = tl.load(
            b_bh + t_offs[:, None] * stride_bt + offs_n[None, :].to(tl.int64) * stride_bn,
            mask=l_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        c_c = tl.load(
            c_bh + t_offs[:, None] * stride_ct + offs_n[None, :].to(tl.int64) * stride_cn,
            mask=l_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        x_c = tl.load(
            x_bh + t_offs[:, None] * stride_xt + offs_p[None, :].to(tl.int64) * stride_xp,
            mask=l_mask[:, None] & p_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        # 1. Diagonal intra-chunk output: (C @ B^T * exp(segsum(A))) @ X
        cb = tl.dot(c_c, tl.trans(b_c))
        segsum = tl.where(causal_mask, a_cumsum[:, None] - a_cumsum[None, :], -float("inf"))
        m_mat = cb * tl.exp(segsum)
        y_c = tl.dot(m_mat, x_c)

        # 2. Off-diagonal state-to-output contribution: (C * exp(A_cumsum)) @ running_state^T
        c_scaled = c_c * tl.exp(tl.where(l_mask, a_cumsum, -float("inf")))[:, None]
        y_c = tl.dot(c_scaled, tl.trans(running_state), y_c)

        tl.store(
            y_bh + t_offs[:, None] * stride_yt + offs_p[None, :].to(tl.int64) * stride_yp,
            y_c,
            mask=l_mask[:, None] & p_mask[None, :],
        )

        # 3. Inter-chunk state recurrence (not needed after the final chunk since final state is not returned)
        if c < num_chunks - 1:
            a_end = tl.sum(tl.where(offs_l == L_len - 1, a_cumsum, 0.0), axis=0)
            decay_states = tl.exp(tl.where(l_mask, a_end - a_cumsum, -float("inf")))
            b_scaled = b_c * decay_states[:, None]
            state_intra = tl.dot(tl.trans(x_c), b_scaled)
            running_state = running_state * tl.exp(a_end) + state_intra


class ModelNew(nn.Module):
    """
    Single-pass fused Mamba-2 SSD Triton implementation.
    Eliminates all intermediate 5D/4D HBM allocations (segsum, L, states, decay_chunk, Y_diag, Y_off)
    and folds the inter-chunk recurrence directly in registers.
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
        if X.dtype != torch.float32:
            X = X.float()

        B_cur, T, H, P = X.shape
        if B_cur == 0 or T == 0:
            return torch.empty_like(X)

        L_len = self.block_len
        num_chunks = T // L_len
        N_dim = self.d_state

        A_in = self.A[:B_cur] if B_cur != self.A.shape[0] else self.A
        B_in = self.B[:B_cur] if B_cur != self.B.shape[0] else self.B
        C_in = self.C[:B_cur] if B_cur != self.C.shape[0] else self.C
        if A_in.dtype != torch.float32:
            A_in = A_in.float()
        if B_in.dtype != torch.float32:
            B_in = B_in.float()
        if C_in.dtype != torch.float32:
            C_in = C_in.float()

        has_init = initial_states is not None
        if has_init:
            init_s = initial_states[:, 0] if initial_states.ndim == 5 else initial_states
            if init_s.dtype != torch.float32:
                init_s = init_s.float()
        else:
            init_s = X

        Y = torch.empty((B_cur, T, H, P), device=X.device, dtype=torch.float32)

        block_l = max(16, triton.next_power_of_2(L_len))
        block_p = max(16, triton.next_power_of_2(P))
        block_n = max(16, triton.next_power_of_2(N_dim))

        _mamba2_ssd_kernel[(B_cur * H,)](
            X,
            A_in,
            B_in,
            C_in,
            init_s,
            Y,
            X.stride(0),
            X.stride(1),
            X.stride(2),
            X.stride(3),
            A_in.stride(0),
            A_in.stride(1),
            A_in.stride(2),
            B_in.stride(0),
            B_in.stride(1),
            B_in.stride(2),
            B_in.stride(3),
            C_in.stride(0),
            C_in.stride(1),
            C_in.stride(2),
            C_in.stride(3),
            init_s.stride(0),
            init_s.stride(1),
            init_s.stride(2),
            init_s.stride(3),
            Y.stride(0),
            Y.stride(1),
            Y.stride(2),
            Y.stride(3),
            H,
            num_chunks,
            L_len=L_len,
            P_dim=P,
            N_dim=N_dim,
            BLOCK_L=block_l,
            BLOCK_P=block_p,
            BLOCK_N=block_n,
            HAS_INIT=has_init,
        )
        return Y
