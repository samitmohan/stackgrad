import numpy as np

from . import backend
from .attention import Attention, KVCache, rope_tables
from .checkpoint import checkpoint
from .layers import SKIP_INIT, DepthAttention, Embedding, Linear, RMSNorm, SiLUMLP, SwiGLU
from .module import Module
from .moe import MoE
from .sampling import sample, sample_on_device
from .tensor import Tensor, grad_enabled, no_grad


def trunc_normal(shape, std):
  """N(0, std^2) resampled until every value lies within 3 std."""
  x = np.random.randn(*shape)
  while (bad := np.abs(x) > 3).any():
    x[bad] = np.random.randn(bad.sum())
  return (x * std).astype(np.float32)


FEED_FORWARD = {"swiglu": SwiGLU, "silu": SiLUMLP, "moe": MoE}


class Block(Module):
  """Attention, then a feed-forward, each added to its input. norm, rope, and ffn set the CS336 ablations."""
  def __init__(self, d_model, n_heads, n_kv_heads, d_ff, rope_theta, head_dim=None, qk_norm=False, norm_eps=1e-5,
               norm="pre", rope=True, ffn="swiglu"):
    super().__init__()
    self.norm = norm
    self.attn_norm = None if norm == "none" else RMSNorm(d_model, norm_eps)
    self.attn = Attention(d_model, n_heads, n_kv_heads, rope_theta, head_dim, qk_norm, norm_eps, rope)
    self.ffn_norm = None if norm == "none" else RMSNorm(d_model, norm_eps)
    self.ffn = FEED_FORWARD[ffn](d_model, d_ff)

  def forward(self, x, cache=None, pad=None):
    if self.norm == "post":  # the original transformer's order
      x = self.attn_norm(x + self.attn(x, cache, pad))
      return self.ffn_norm(x + self.ffn(x))
    if self.norm == "none":
      x = x + self.attn(x, cache, pad)
      return x + self.ffn(x)
    x = x + self.attn(self.attn_norm(x), cache, pad)
    return x + self.ffn(self.ffn_norm(x))

  def sublayers(self, cache=None, pad=None):
    """Attention and feed-forward as functions of their input, without forward()'s residual adds."""
    def attention(x):
      return self.attn(self.attn_norm(x), cache, pad)

    def feed_forward(x):
      return self.ffn(self.ffn_norm(x))
    return [attention, feed_forward]


class TransformerLM(Module):
  """Decoder-only transformer LM: the CS336 model by default, Qwen3 with the options qwen3.py sets."""
  def __init__(self, vocab_size, context_length, d_model, n_layers, n_heads, d_ff,
               n_kv_heads=None, rope_theta=10000.0, head_dim=None, qk_norm=False, norm_eps=1e-5, tie_embeddings=False,
               norm="pre", rope=True, ffn="swiglu", attn_res=False, attn_res_block=8):
    super().__init__()
    assert not attn_res or norm == "pre", "Attention Residuals is defined on pre-norm blocks"
    self.context_length = context_length
    self.attn_res_block = attn_res_block
    self.depth = [DepthAttention(d_model, norm_eps) for _ in range(2 * n_layers + 1)] if attn_res else None
    self.embed = Embedding(vocab_size, d_model)
    self.blocks = [Block(d_model, n_heads, n_kv_heads, d_ff, rope_theta, head_dim, qk_norm, norm_eps, norm, rope, ffn)
                   for _ in range(n_layers)]
    self.norm = None if norm == "none" else RMSNorm(d_model, norm_eps)  # "none" removes every RMSNorm, the final one too
    self.head = None if tie_embeddings else Linear(d_model, vocab_size, bias=False)
    self.checkpoint_blocks = False  # recompute each block in backward instead of storing its activations

    if getattr(SKIP_INIT, "on", False):  # a checkpoint will overwrite every weight
      return
    for p in self.parameters():  # CS336 init
      if p.ndim == 2:
        p.data = trunc_normal(p.shape, np.sqrt(2.0 / sum(p.shape)))
    self.embed.weight.data = trunc_normal(self.embed.weight.shape, 1.0)

  def forward(self, idx, caches=None, pad=None):
    """idx (B, T) ints -> logits (B, T, vocab); caches is one KVCache per block, pad (B,) the left padding."""
    return self.project(self.hidden(idx, caches, pad))

  def hidden(self, idx, caches=None, pad=None):
    """Final normalized hidden states (B, T, d_model): the model without the output projection."""
    x = self.embed(idx)
    continuing = caches is not None and caches[0].n > 0
    can_compile = hasattr(backend.get(x.device), "capture") and pad is None and not grad_enabled()
    if continuing and can_compile:
      return self._decode(x, caches)
    return self._layers(x, caches, pad)

  def _layers(self, x, caches, pad=None):
    if self.depth is not None:
      x = self.attn_res(x, caches, pad)
    else:
      for i, block in enumerate(self.blocks):
        if self.checkpoint_blocks and caches is None and pad is None:
          x = checkpoint(block, x)
        else:
          x = block(x, None if caches is None else caches[i], pad)
    return x if self.norm is None else self.norm(x)

  # Generating a token runs the same few hundred ops every time. On a backend that can compile a function (Metal), the first
  # step is traced and the later ones replay it. A trace is fixed to its shapes, so everything that changes from step to step
  # goes in as an array: the token, the position, its rope angles, and every layer's k and v. It also bakes in the weights, so
  # it lives on the first cache and goes away with it.
  def _decode(self, x, caches):
    T, first, attn = x.shape[1], caches[0], self.blocks[0].attn
    for cache in caches:
      cache.reserve(T)  # may change the shapes, and then the step compiles again
    if first.trace is None:
      first.trace = backend.get(x.device).capture(self._decode_step)

    cos, sin = rope_tables(first.n, T, attn.head_dim, attn.rope_theta)
    position = Tensor([first.n], device=x.device)
    buffers = [t for cache in caches for t in (cache.k, cache.v)]
    h, *buffers = first.trace(x, x._const(cos), x._const(sin), position, *buffers)
    for cache, k, v in zip(caches, buffers[::2], buffers[1::2]):
      cache.k, cache.v, cache.n = k, v, cache.n + T
    return h

  def _decode_step(self, x, cos, sin, position, *buffers):
    caches = [KVCache(k, v, position.data, rope=(cos, sin)) for k, v in zip(buffers[::2], buffers[1::2])]
    h = self._layers(x, caches)
    return [h, *[t for cache in caches for t in (cache.k, cache.v)]]

  def attn_res(self, x, caches=None, pad=None):
    """Block Attention Residuals over the embedding x: the hidden states before the final norm."""
    # shortcut: no activation checkpointing here; add it per block if attn_res ever trains a model too big to fit
    sublayers = []
    for i, block in enumerate(self.blocks):
      sublayers += block.sublayers(None if caches is None else caches[i], pad)

    finished = [x]  # the sum of each finished group of sublayers, the embedding first
    current = None  # the sum of the group being built
    for i, sublayer in enumerate(sublayers):
      sources = finished if current is None else [*finished, current]
      out = sublayer(self.depth[i](sources))
      current = out if current is None else current + out
      if (i + 1) % self.attn_res_block == 0:
        finished.append(current)
        current = None
    return self.depth[-1](finished if current is None else [*finished, current])

  def project(self, h):
    """Hidden states -> logits, through the head or the tied embedding table."""
    return self.head(h) if self.head is not None else h @ self.embed.weight.T

  def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None, eos_id=None, pad=None):
    """Extends idx (B, T0) by up to max_new_tokens until every row emits eos_id; pad (B,) is left padding."""
    idx = np.asarray(idx)
    assert idx.shape[1] + max_new_tokens <= self.context_length, "prompt + new tokens exceed context_length"
    caches = [KVCache() for _ in self.blocks]
    done = np.zeros(len(idx), dtype=bool)
    with no_grad():
      logits = self.project(self.hidden(idx, caches, pad)[:, -1])  # reads the prompt; only its last position predicts a new token
      for _ in range(max_new_tokens):
        if top_k is None and top_p is None:
          next_id = sample_on_device(logits, temperature)
        else:
          next_id = sample(logits.numpy(), temperature, top_k, top_p)
        idx = np.concatenate([idx, next_id[:, None]], axis=1)
        if eos_id is not None:
          done |= next_id == eos_id
          if done.all():
            break
        logits = self.project(self.hidden(next_id[:, None], caches, pad)[:, -1])  # reads just the new token
    return idx
