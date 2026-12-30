import math

import numpy as np


# A primitive op, PyTorch's torch.autograd.Function with self in place of ctx. forward() takes raw arrays (NumPy, MLX or
# CuPy, through self.xp) and keeps on self what backward() will need; backward(grad) takes the gradient of the output and
# returns one gradient per input. out_shape and out_dtype say what forward will return, before it runs (tensors are lazy).
class Function:
  differentiable = True

  def __init__(self, xp, *parents):
    self.xp = xp
    self.parents = parents
    self.needs_grad = [p.requires_grad for p in parents]

  def forward(self, *args, **kwargs):
    raise NotImplementedError

  def backward(self, grad):
    raise NotImplementedError

  def out_shape(self, *shapes, **kwargs):
    return np.broadcast_shapes(*shapes)

  def out_dtype(self, *dtypes, **kwargs):
    # the dtype the backend gives when it mixes these, found by adding a zero of each (float16 + float32 -> float32)
    out = dtypes[0]
    for d in dtypes[1:]:
      if d != out:
        out = (self.xp.asarray(0, dtype=out) + self.xp.asarray(0, dtype=d)).dtype
    return out


# the shape after a sum or max over `axis` (all axes if None): reduced dims become 1 with keepdims, else they're dropped
def _reduced(shape, axis, keepdims):
  axes = range(len(shape)) if axis is None else [a % len(shape) for a in np.atleast_1d(axis)]
  return tuple(1 if i in axes else d for i, d in enumerate(shape) if keepdims or i not in axes)


# sums a gradient back down to `shape`: over the leading dims broadcasting added, then over each dim that was 1
def unbroadcast(grad, shape):
  while grad.ndim > len(shape):
    grad = grad.sum(axis=0)
  for i, size in enumerate(shape):
    if size == 1 and grad.shape[i] != 1:
      grad = grad.sum(axis=i, keepdims=True)
  return grad


class Recip(Function):
  def forward(self, x):
    self.out = 1.0 / x
    return self.out

  # d(1/x)/dx = -1/x^2, and out is 1/x
  def backward(self, grad):
    return (-grad * self.out * self.out,)


class Exp(Function):
  def forward(self, x):
    self.out = self.xp.exp(x)
    return self.out

  # d(e^x)/dx = e^x, the output itself
  def backward(self, grad):
    return (grad * self.out,)


class Log(Function):
  def forward(self, x):
    self.x = x
    return self.xp.log(x)

  # d(ln x)/dx = 1/x
  def backward(self, grad):
    return (grad / self.x,)


class Sigmoid(Function):
  # a primitive: composed from exp/recip, a very negative x gives 0 * inf = nan in backward
  def forward(self, x):
    self.out = self.xp.sigmoid(x)
    return self.out

  # ds/dx = s * (1 - s)
  def backward(self, grad):
    return (grad * self.out * (1.0 - self.out),)


class Pow(Function):
  def forward(self, x, c):
    self.x, self.c = x, c
    return x ** c

  # d(x^c)/dx = c * x^(c-1)
  def backward(self, grad):
    return (grad * self.c * self.x ** (self.c - 1),)


class Cast(Function):
  def forward(self, x, dtype):
    self.dtype = x.dtype
    return x.astype(dtype)

  def backward(self, grad):
    return (grad.astype(self.dtype),)

  def out_dtype(self, x, dtype):
    return dtype


# binary ops: inputs that need a gradient arrive already expanded to the output shape

class Add(Function):
  def forward(self, x, y):
    return x + y

  # x + y changes one for one with each input
  def backward(self, grad):
    return grad, grad


class Mul(Function):
  def forward(self, x, y):
    self.x, self.y = x, y
    return x * y

  # product rule: x gets grad * y, y gets grad * x, skipped for an input that needs no gradient
  def backward(self, grad):
    return (grad * self.y if self.needs_grad[0] else None,
            grad * self.x if self.needs_grad[1] else None)


class Where(Function):
  def forward(self, x, y, cond):
    self.cond = cond
    return self.xp.where(cond, x, y)

  # each element's gradient goes to the input that element came from
  def backward(self, grad):
    zero = self.xp.zeros_like(grad)
    return self.xp.where(self.cond, grad, zero), self.xp.where(self.cond, zero, grad)

  def out_dtype(self, x, y, cond):
    return super().out_dtype(x, y)


class Less(Function):
  differentiable = False

  def forward(self, x, y):
    return (x < y).astype(self.xp.float32)

  def out_dtype(self, x, y):
    return self.xp.float32


class Sum(Function):
  def forward(self, x, axis, keepdims):
    self.shape, self.axis, self.keepdims = x.shape, axis, keepdims
    return x.sum(axis=axis, keepdims=keepdims)

  def out_shape(self, x, axis, keepdims):
    return _reduced(x, axis, keepdims)

  # every input element went into the sum once, so each gets the gradient of the sum it landed in
  def backward(self, grad):
    if self.axis is not None and not self.keepdims:
      grad = self.xp.expand_dims(grad, self.axis)
    return (self.xp.broadcast_to(grad, self.shape),)


class Max(Function):
  def forward(self, x, axis, keepdims):
    self.x, self.axis, self.keepdims = x, axis, keepdims
    self.out = x.max(axis=axis, keepdims=True)
    return self.out if keepdims else x.max(axis=axis)

  def out_shape(self, x, axis, keepdims):
    return _reduced(x, axis, keepdims)

  def backward(self, grad):
    # ties split the gradient evenly
    mask = (self.x == self.out).astype(self.x.dtype)
    mask = mask / mask.sum(axis=self.axis, keepdims=True)
    if self.axis is not None and not self.keepdims:
      grad = self.xp.expand_dims(grad, self.axis)
    return (mask * grad,)


class Reshape(Function):
  def forward(self, x, shape):
    self.shape = x.shape
    return x.reshape(shape)

  # the same numbers, back in the input's shape
  def backward(self, grad):
    return (grad.reshape(self.shape),)

  def out_shape(self, x, shape):
    size = math.prod(x)
    known = math.prod(d for d in shape if d != -1)
    out = tuple(size // known if d == -1 else d for d in shape)
    assert math.prod(out) == size, f"cannot reshape {x} into {shape}"
    return out


class Permute(Function):
  def forward(self, x, order):
    self.order = order
    return x.transpose(order)

  # move each axis back where it came from
  def backward(self, grad):
    inverse = [self.order.index(i) for i in range(len(self.order))]
    return (grad.transpose(inverse),)

  def out_shape(self, x, order):
    return tuple(x[i] for i in order)


class Expand(Function):
  """x already has the target rank; Tensor.expand adds the leading dims."""
  def forward(self, x, shape):
    self.shape = x.shape
    return self.xp.broadcast_to(x, shape)

  # a broadcast element was read many times, so its gradient is the sum of theirs
  def backward(self, grad):
    return (unbroadcast(grad, self.shape),)

  def out_shape(self, x, shape):
    return tuple(shape)


class Index(Function):
  def forward(self, x, key):
    self.shape, self.key = x.shape, key
    return x[key]

  def backward(self, grad):
    # scatter_add: an index picked twice gets both gradients
    return (self.xp.scatter_add(self.shape, self.key, grad),)

  def out_shape(self, x, key):
    # index a fake array of shape x, whose elements all share one byte, and read the result's shape. The key moves to NumPy:
    # an index array only needs its shape, so zeros stand in; a bool mask keeps its values, since its count of True sets the size
    def numpy_key(k):
      if not hasattr(k, "dtype"):
        return k
      if "bool" in str(k.dtype):
        return self.xp.to_numpy(k)
      return np.zeros(tuple(k.shape), dtype=np.intp)
    key = tuple(map(numpy_key, key)) if isinstance(key, tuple) else numpy_key(key)
    fake = np.lib.stride_tricks.as_strided(np.zeros(1, np.uint8), shape=x, strides=(0,) * len(x))
    # shortcut: a gather allocates one byte per result element here, compute the shape if it shows in a profile
    return fake[key].shape


class Cat(Function):
  def forward(self, *xs, axis):
    self.axis = axis
    self.bounds = []
    end = 0
    for x in xs:
      self.bounds.append((end, end + x.shape[axis]))
      end += x.shape[axis]
    return self.xp.concatenate(xs, axis=axis)

  # each input gets its own slice of the gradient
  def backward(self, grad):
    index = [slice(None)] * grad.ndim
    grads = []
    for start, end in self.bounds:
      index[self.axis] = slice(start, end)
      grads.append(grad[tuple(index)])
    return tuple(grads)

  def out_shape(self, *shapes, axis):
    axis %= len(shapes[0])
    return shapes[0][:axis] + (sum(s[axis] for s in shapes),) + shapes[0][axis + 1:]


class Im2col(Function):
  def forward(self, x, kh, kw, stride, padding, dilation):
    self.args = (x.shape, kh, kw, stride, padding, dilation)
    return self.xp.im2col(x, kh, kw, stride, padding, dilation)

  # col2im adds each patch's gradient back onto the pixels it came from
  def backward(self, grad):
    return (self.xp.col2im(grad, *self.args),)

  def out_shape(self, x, kh, kw, stride, padding, dilation):
    n, c, h, w = x
    oh = (h + 2 * padding - dilation * (kh - 1) - 1) // stride + 1
    ow = (w + 2 * padding - dilation * (kw - 1) - 1) // stride + 1
    return (n * oh * ow, c * kh * kw)


class Col2im(Function):
  """Im2col's mirror image: each one's forward is the other's backward, which is why a transposed conv upsamples."""
  def forward(self, x, shape, kh, kw, stride, padding):
    self.args = (kh, kw, stride, padding)
    return self.xp.col2im(x, shape, kh, kw, stride, padding)

  def backward(self, grad):
    return (self.xp.im2col(grad, *self.args),)

  def out_shape(self, x, shape, kh, kw, stride, padding):
    return tuple(shape)


# a primitive: as broadcast-multiply-sum it would lose BLAS

class Matmul(Function):
  def forward(self, x, y):
    self.x, self.y = x, y
    return x @ y

  # for out = x @ y: dx = grad @ y^T and dy = x^T @ grad, summed over any batch dims an input was broadcast across
  def backward(self, grad):
    return (unbroadcast(grad @ self.y.swapaxes(-1, -2), self.x.shape) if self.needs_grad[0] else None,
            unbroadcast(self.x.swapaxes(-1, -2) @ grad, self.y.shape) if self.needs_grad[1] else None)

  # NumPy's matmul shape rule: batch dims broadcast, (n, k) @ (k, m) -> (n, m); a 1-d x is one row and a 1-d y one column,
  # and that added dim leaves the result
  def out_shape(self, x, y):
    xs = (1,) + x if len(x) == 1 else x
    ys = y + (1,) if len(y) == 1 else y
    assert xs[-1] == ys[-2], f"cannot multiply {x} by {y}"
    out = np.broadcast_shapes(xs[:-2], ys[:-2]) + (xs[-2], ys[-1])
    if len(x) == 1:
      out = out[:-2] + out[-1:]
    return out[:-1] if len(y) == 1 else out


class Attention(Function):
  """softmax(q @ k^T / sqrt(D)) @ v, where a group of q heads shares each k, v head. One op, so a backend can fuse it."""
  def scores(self, q, k):
    """How well each query matches each key, (B, H, T, S), with -inf where it must not look."""
    xp = self.xp
    T, S, D = q.shape[2], k.shape[2], q.shape[3]
    k = xp.repeat(k, q.shape[1] // k.shape[1], axis=1)
    # a sum of D products grows like sqrt(D); dividing it out keeps the softmax from putting everything on one key
    scores = q @ k.swapaxes(-1, -2) * D ** -0.5
    if self.causal:
      # query i is token n - T + i (a kv cache holds the tokens before it), and it must not see a later key or an unwritten
      # cache slot: key j is hidden when j - i > n - T. n can be an array inside a compiled trace, so the compare runs in xp
      key_minus_query = xp.asarray(np.arange(S) - np.arange(T)[:, None])  # (T, S)
      hidden = key_minus_query > self.n - T
      scores = scores + xp.where(hidden, -xp.inf, 0.0).astype(q.dtype)
    if self.key_bias is not None:
      scores = scores + xp.asarray(self.key_bias, dtype=q.dtype)[:, None, None, :]
    return scores

  def forward(self, q, k, v, key_bias=None, causal=True, n=None):
    """key_bias: optional (B, S) array added to each key's score (left-padding mask); n: keys written, all S if None."""
    self.key_bias, self.causal = key_bias, causal
    self.n = k.shape[2] if n is None else n
    self.weights = None

    fused = getattr(self.xp, "fused_attention", None)
    result = fused(q, k, v, self.n) if fused and causal and key_bias is None else None  # the kernels take no mask
    if result is None:
      result = self.plain_forward(q, k, v)
    out, log_sum_exp = result
    self.saved = q, k, v, out, log_sum_exp.astype(q.dtype)
    return out

  def plain_forward(self, q, k, v):
    xp = self.xp
    scores = self.scores(q, k)
    # softmax, with the largest score subtracted so exp can't overflow
    top = scores.max(axis=-1, keepdims=True)
    exps = xp.exp(scores - top)
    total = exps.sum(axis=-1, keepdims=True)
    self.weights = exps / total
    out = self.weights @ xp.repeat(v, q.shape[1] // k.shape[1], axis=1)
    return out, (top + xp.log(total))[..., 0]

  def backward(self, grad):
    q, k, v, out, log_sum_exp = self.saved
    xp = self.xp
    weights = self.weights
    if weights is None:  # a kernel ran the forward and kept no weights, since T x S of them is the biggest array here
      if hasattr(xp, "fused_attention_backward"):
        return xp.fused_attention_backward(q, k, v, out, log_sum_exp, grad)
      weights = xp.exp(self.scores(q, k) - log_sum_exp[..., None])  # softmax again, with its bottom half already known

    B, kv_heads, S, D = k.shape
    group = q.shape[1] // kv_heads
    k_wide, v_wide = xp.repeat(k, group, axis=1), xp.repeat(v, group, axis=1)

    # out = weights @ v is a matmul, so its two gradients are the usual ones
    dv = weights.swapaxes(-1, -2) @ grad
    dweights = grad @ v_wide.swapaxes(-1, -2)
    # through the softmax: raising one score takes weight from the others, so subtract the row's weighted average, which
    # is sum(weights * dweights) = sum(grad * out)
    average = (grad * out).sum(axis=-1, keepdims=True)
    dscores = weights * (dweights - average) * D ** -0.5
    # scores = q @ k^T is a matmul too
    dq = dscores @ k_wide
    dk = dscores.swapaxes(-1, -2) @ q

    # a k, v head served `group` query heads, so it sums the gradients they send back
    def sum_group(d):
      return d.reshape(B, kv_heads, group, S, D).sum(axis=2)
    return dq, sum_group(dk), sum_group(dv)

  def out_shape(self, q, k, v, **kwargs):
    return q[:-1] + v[-1:]

  def out_dtype(self, q, k, v, **kwargs):
    return q


class Write(Function):
  """buf with x written along axis 2 from position pos: a KV cache's next slots, in place where the backend allows."""
  def forward(self, buf, x, pos):
    if hasattr(self.xp, "write"):  # Metal's, which also takes pos as an array, inside a compiled trace
      return self.xp.write(buf, x, pos)
    buf[:, :, pos:pos + x.shape[2]] = x
    return buf

  def out_shape(self, buf, x, pos):
    return buf
