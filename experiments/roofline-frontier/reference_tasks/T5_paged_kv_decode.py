import math

import torch
import torch.nn as nn


class Model(nn.Module):
    """
    Grouped-query attention decode step over a paged KV cache with INT8 pages.

    Each of the batch_size sequences has one new query token and a variable-length history stored
    in fixed-size pages scattered through a shared page pool (non-contiguous). Keys and values are
    INT8 with one float16 scale per (page, key-value head). Page 0 is a padding page: block_table
    entries past a sequence's last page point at page 0 and must be ignored.

    This reference gathers every page slot for every sequence, dequantizes to float32 and runs a
    masked dense softmax.
    """
    def __init__(self, n_q_heads, n_kv_heads, head_dim, page_size):
        super(Model, self).__init__()
        assert n_q_heads % n_kv_heads == 0
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.sm_scale = 1.0 / math.sqrt(head_dim)

    def forward(self, q, k_cache, v_cache, k_scale, v_scale, block_table, seq_lens):
        """
        Args:
            q: (batch, n_q_heads, head_dim) bfloat16, the query of the new token.
            k_cache, v_cache: (num_pages, page_size, n_kv_heads, head_dim) int8.
            k_scale, v_scale: (num_pages, n_kv_heads) float16.
            block_table: (batch, max_pages_per_seq) int32 physical page ids.
            seq_lens: (batch,) int32 number of valid cached tokens per sequence.
        Returns:
            (batch, n_q_heads, head_dim) bfloat16.
        """
        b, hq, d = q.shape
        hkv = self.n_kv_heads
        g = hq // hkv
        ps = self.page_size
        max_pages = block_table.shape[1]
        t = max_pages * ps
        bt = block_table.long()
        k = k_cache[bt].float() * k_scale[bt].float()[:, :, None, :, None]
        v = v_cache[bt].float() * v_scale[bt].float()[:, :, None, :, None]
        k = k.reshape(b, t, hkv, d)
        v = v.reshape(b, t, hkv, d)
        qf = q.float().view(b, hkv, g, d)
        logits = torch.einsum("bhgd,bthd->bhgt", qf, k) * self.sm_scale
        pos = torch.arange(t, device=q.device)
        valid = pos[None, :] < seq_lens[:, None].long()
        logits = logits.masked_fill(~valid[:, None, None, :], float("-inf"))
        p = torch.softmax(logits, dim=-1)
        out = torch.einsum("bhgt,bthd->bhgd", p, v)
        return out.reshape(b, hq, d).to(q.dtype)


batch_size = 64
min_seq_len = 128
max_seq_len = 4096
page_size = 16
n_q_heads = 32
n_kv_heads = 8
head_dim = 128


def get_inputs():
    lens = torch.randint(min_seq_len, max_seq_len + 1, (batch_size,), dtype=torch.int32)
    if batch_size >= 2:
        lens[0] = min_seq_len
        lens[-1] = max_seq_len
    pages_per_seq = (lens + page_size - 1) // page_size
    max_pages = (max_seq_len + page_size - 1) // page_size
    total_pages = int(pages_per_seq.sum())
    physical = torch.randperm(total_pages) + 1  # page 0 is the padding page
    block_table = torch.zeros(batch_size, max_pages, dtype=torch.int32)
    cursor = 0
    for i in range(batch_size):
        n = int(pages_per_seq[i])
        block_table[i, :n] = physical[cursor:cursor + n].to(torch.int32)
        cursor += n
    num_pages = total_pages + 1
    k_cache = torch.randint(-127, 128, (num_pages, page_size, n_kv_heads, head_dim), dtype=torch.int8)
    v_cache = torch.randint(-127, 128, (num_pages, page_size, n_kv_heads, head_dim), dtype=torch.int8)
    k_scale = (torch.rand(num_pages, n_kv_heads) * 0.02 + 0.005).to(torch.float16)
    v_scale = (torch.rand(num_pages, n_kv_heads) * 0.02 + 0.005).to(torch.float16)
    q = torch.randn(batch_size, n_q_heads, head_dim).to(torch.bfloat16)
    return [q, k_cache, v_cache, k_scale, v_scale, block_table, lens]


def get_init_inputs():
    return [n_q_heads, n_kv_heads, head_dim, page_size]
