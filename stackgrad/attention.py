import math

import numpy as np

from . import backend, mlops
from .layers import Linear, RMSNorm
from .module import Module
from .tensor import Tensor, _apply, cat


def rope_tables(start, T, D, theta):
  """cos and sin (B or 1, 1, T, D/2) of the angles at positions start .. start + T - 1, in Llama/Qwen's half-split layout."""
  # each pair of features turns like a clock hand as the position grows, the first pair fastest. The dot product of two turned
  # vectors depends only on how far apart they are, so attention sees relative positions
  half = D // 2
  positions = np.reshape(start, (-1, 1, 1)) + np.arange(T)[:, None]  # (B or 1, T, 1)
  angles = (positions * theta ** (-np.arange(half) / half))[:, None]  # (B or 1, 1, T, D/2)
  return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def apply_rope(x, cos, sin):
  """Rotates each (x[i], x[i + D/2]) pair by its position's angle, from rope_tables."""
  half = x.shape[-1] // 2
  x1, x2 = x[..., :half], x[..., half:]
  return cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def scaled_dot_product_attention(q, k, v, pad=None, causal=True, n=None):
  """Each query's average of the values, weighted by how well it matches their keys.

  q is (B, heads, T, D) and k, v are (B, kv heads, S, D). The queries are the last T of the first n positions (all S if n is
  None), and pad (B,) says how many positions at the start of each row are padding.
  """
  key_bias = None
  if pad is not None:
    # -1e9, not -inf: a padding query sees only padding, and an all -inf softmax is NaN that leaks via 0 * NaN
    key_bias = np.where(np.arange(k.shape[2]) < np.asarray(pad)[:, None], -1e9, 0.0).astype(np.float32)
  return _apply(mlops.Attention, q, k, v, key_bias=key_bias, causal=causal, n=n)


class KVCache:
  """The keys and values of the tokens read so far, so that adding a token doesn't mean reading them all again.

  They live in buffers longer than needed, (B, kv heads, room, D), and `n` counts the positions filled.
  """
  def __init__(self, k=None, v=None, n=0, rope=None):
    self.k, self.v, self.n = k, v, n
    # the next two are only for the compiled decode step in gpt.py: the (cos, sin) it brings along (n is then an array and not
    # an int), and the compiled step itself, which a model keeps on its first cache
    self.rope, self.trace = rope, None

  # shortcut: growing copies the buffers and recompiles the decode trace (~20 ms, measured), once per 256 positions; size them up
  # front if long generations show it
  def reserve(self, T):
    """Makes room for T more positions."""
    room = self.k.shape[2]
    if self.n + T <= room:
      return
    new_room = math.ceil((self.n + T) / 256) * 256  # in steps, so most tokens leave the shapes alone
    grow = ((0, 0), (0, 0), (0, new_room - room), (0, 0))

    def longer(t):
      return Tensor(backend.get(t.device).pad(t.data, grow), device=t.device)
    self.k, self.v = longer(self.k), longer(self.v)

  def update(self, k, v):
    """Adds the k, v (B, kv heads, T, D) of T new tokens. Returns the whole buffers, valid up to the new n."""
    if self.k is None:
      self.k, self.v = k[:, :, :0], v[:, :, :0]  # right in every dim but the length, which reserve() grows
    if self.rope is None:  # the compiled step can't grow a buffer, so its caller made room
      self.reserve(k.shape[2])
    self.k = _apply(mlops.Write, self.k, k, pos=self.n)
    self.v = _apply(mlops.Write, self.v, v, pos=self.n)
    self.n = self.n + k.shape[2]
    return self.k, self.v


class Attention(Module):
  """Multi-head attention with RoPE and grouped-query heads; qk_norm adds Qwen3's per-head RMSNorm on q, k."""
  def __init__(self, d_model, n_heads, n_kv_heads=None, rope_theta=10000.0, head_dim=None, qk_norm=False, norm_eps=1e-5,
               rope=True):
    super().__init__()
    self.rope = rope  # False is the NoPE ablation: causal masking alone orders tokens
    self.n_heads = n_heads
    self.n_kv_heads = n_kv_heads or n_heads
    self.head_dim = head_dim or d_model // n_heads
    self.rope_theta = rope_theta
    self.q_proj = Linear(d_model, n_heads * self.head_dim, bias=False)
    self.k_proj = Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
    self.v_proj = Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
    self.o_proj = Linear(n_heads * self.head_dim, d_model, bias=False)
    self.q_norm = RMSNorm(self.head_dim, norm_eps) if qk_norm else None
    self.k_norm = RMSNorm(self.head_dim, norm_eps) if qk_norm else None
    self.record, self.recorded = False, None  # record=True keeps the last q and k, for drawing attention maps

  def positions(self, T, cache, pad):
    """The rope tables for the T tokens being read, which follow whatever the cache holds."""
    if cache is not None and cache.rope is not None:
      return cache.rope
    start = 0 if cache is None else cache.n
    if pad is not None:
      start = start - np.asarray(pad)  # each row's first real token sits at position 0, after its left padding
    return rope_tables(start, T, self.head_dim, self.rope_theta)

  def forward(self, x, cache=None, pad=None):
    B, T, _ = x.shape
    q = self.q_proj(x).reshape(B, T, self.n_heads, self.head_dim)
    k = self.k_proj(x).reshape(B, T, self.n_kv_heads, self.head_dim)
    v = self.v_proj(x).reshape(B, T, self.n_kv_heads, self.head_dim)
    if self.q_norm is not None:
      q, k = self.q_norm(q), self.k_norm(k)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)  # (B, heads, T, D): each head attends on its own
    if self.rope:
      cos, sin = self.positions(T, cache, pad)
      q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    if self.record:
      self.recorded = q.numpy(), k.numpy()

    n = None
    if cache is not None:
      k, v = cache.update(k, v)
      n = cache.n
      if cache.rope is None:  # the compiled step needs fixed shapes, so there the attention op skips the unwritten slots
        k, v = k[:, :, :n], v[:, :, :n]
    out = scaled_dot_product_attention(q, k, v, pad, n=n)              # (B, heads, T, D)
    return self.o_proj(out.transpose(1, 2).reshape(B, T, -1))          # the heads side by side again, then mixed
