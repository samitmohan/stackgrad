import numpy as np

from . import backend
from .layers import Linear
from .module import Module
from .tensor import Tensor

# Storing a weight in 4 or 8 bits means naming a few evenly spaced values and keeping, for each weight, which one is nearest.


def quantize_symmetric(w, bits=8, axis=None):
  """Codes and scales with w ~ codes * scale. Zero stays exactly zero. axis=0 gives each row of w its own scale."""
  biggest_code = 2 ** (bits - 1) - 1  # 127 for int8
  # one scale for the whole matrix is set by its single largest weight, so rows of small weights round to nothing
  reduce_over = None if axis is None else tuple(d for d in range(w.ndim) if d != axis)
  scale = np.maximum(np.abs(w).max(axis=reduce_over, keepdims=True), 1e-12) / biggest_code
  return np.round(w / scale).astype(np.int8), scale


def quantize_asymmetric(x, bits=8):
  """Codes, scale and zero point with x ~ (codes - zero) * scale. Uses every code when x is all on one side, as after a ReLU."""
  low, high = min(x.min(), 0.0), max(x.max(), 0.0)  # the range must include 0, so that padding stays exact
  scale = max(high - low, 1e-12) / (2 ** bits - 1)
  zero = int(np.round(-low / scale))
  codes = np.clip(np.round(x / scale) + zero, 0, 2 ** bits - 1).astype(np.uint8)
  return codes, scale, zero


def quantize(w, bits=4, group=64):
  """w (out, in) -> packed uint32 (out, in * bits / 32), scales, biases (out, in / group), in MLX's layout."""
  n_out, n_in = w.shape
  per_word = 32 // bits  # how many codes share one uint32
  assert 32 % bits == 0 and n_in % group == 0 and group % per_word == 0, (w.shape, bits, group)

  # every run of `group` weights gets its own range, so one large weight only costs its 63 neighbors precision
  groups = w.astype(np.float32).reshape(n_out, n_in // group, group)
  low, high = groups.min(axis=-1, keepdims=True), groups.max(axis=-1, keepdims=True)
  scale = np.where(high > low, (high - low) / (2**bits - 1), 1.0)  # a constant group: any scale works, bias carries it
  codes = np.clip(np.round((groups - low) / scale), 0, 2**bits - 1).astype(np.uint32)

  # pack: slide each code to its own bits of the word, then merge them
  words = codes.reshape(n_out, -1, per_word)
  shifts = np.arange(per_word, dtype=np.uint32) * bits
  packed = np.bitwise_or.reduce(words << shifts, axis=-1)
  return packed, scale[..., 0], low[..., 0]


def dequantize(packed, scales, biases, bits, group, xp):
  """The inverse of quantize, in the backend `xp` and in the scales' dtype."""
  n_out = packed.shape[0]
  shifts = xp.asarray(np.arange(32 // bits, dtype=np.uint32) * bits)
  codes = (packed[..., None] >> shifts) & (2**bits - 1)  # slide each code down and mask off its neighbors
  codes = codes.reshape(n_out, -1, group).astype(scales.dtype)
  return (codes * scales[..., None] + biases[..., None]).reshape(n_out, -1)


class QuantLinear(Module):
  """Inference-only, bias-free Linear with group-quantized weights; build it after moving the model."""
  def __init__(self, weight, bits, group):
    super().__init__()
    xp = backend.get(weight.device)
    packed, scales, biases = quantize(weight.numpy().T, bits, group)  # stackgrad keeps (in, out)
    self.device, self.bits, self.group = weight.device, bits, group
    self.packed = xp.asarray(packed)
    self.scales, self.biases = xp.asarray(scales, dtype=weight.dtype), xp.asarray(biases, dtype=weight.dtype)

  def forward(self, x):
    assert not x.requires_grad, "QuantLinear is inference only: run it under no_grad()"
    assert x.device == self.device, f"input on {x.device}, weights on {self.device}"
    xp = backend.get(self.device)
    flat = x.data.reshape(-1, x.shape[-1])
    fused = getattr(xp, "quant_matmul", None)
    if fused is not None and flat.shape[0] <= 8:  # decode: read the packed weights directly
      y = fused(flat, self.packed, self.scales, self.biases, self.bits, self.group)
    else:  # prefill: dequantize once, then one large matmul
      y = flat @ dequantize(self.packed, self.scales, self.biases, self.bits, self.group, xp).T
    return Tensor(y.reshape(*x.shape[:-1], y.shape[-1]), device=self.device)

  def nbytes(self):
    return sum(a.nbytes for a in (self.packed, self.scales, self.biases))


def quantize_model(model, bits=4, group=64):
  """Replaces every TransformerLM matmul, head included, with a QuantLinear; a tied head gets its own copy."""
  for block in model.blocks:
    for parent in (block.attn, block.ffn):
      for name, val in list(parent.__dict__.items()):
        if isinstance(val, Linear):
          assert val.bias is None, f"{name} has a bias"
          setattr(parent, name, QuantLinear(val.weight, bits, group))
  head = model.head.weight if model.head is not None else model.embed.weight.T
  model.head = QuantLinear(head, bits, group)
  return model
