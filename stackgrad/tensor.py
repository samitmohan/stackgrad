import math
import threading

import numpy as np

from . import backend, lazy, mlops

_local = threading.local()  # thread-local: the serving engine's no_grad() must not freeze other threads' graphs
_profiler = None
_autocast = None


def grad_enabled():
  return getattr(_local, "grad_enabled", True)


class no_grad:
  """Context manager to disable gradient tracking during inference."""
  def __enter__(self):
    self._prev = grad_enabled()
    _local.grad_enabled = False
    return self

  def __exit__(self, *args):
    _local.grad_enabled = self._prev


class autocast:
  """Mixed precision: every Linear multiplies in `dtype` ("bfloat16" or "float16"), all else stays float32."""
  def __init__(self, dtype):
    self.dtype = dtype

  def __enter__(self):
    global _autocast
    self._prev, _autocast = _autocast, self.dtype
    return self

  def __exit__(self, *args):
    global _autocast
    _autocast = self._prev


def _to_array(data, device):
  xp = backend.get(device)
  if not hasattr(data, "dtype"):
    data = np.asarray(data, dtype=np.float32)
  data = xp.asarray(data)
  return data if xp.is_float(data.dtype) else data.astype(xp.float32)


def _dims(args):
  # reshape(2, 3) and reshape((2, 3)) both mean (2, 3)
  return tuple(args[0]) if len(args) == 1 and isinstance(args[0], (tuple, list)) else tuple(args)


def _apply(fn, *parents, **kwargs):
  """Records `fn` without running it; a realized parent is held by its array, so a later .data swap can't alter it."""
  device = parents[0].device
  assert all(p.device == device for p in parents), f"tensors on different devices: {[p.device for p in parents]}"
  xp = backend.get(device)
  op = fn(xp, *parents)
  dtype = op.out_dtype(*[p.dtype for p in parents], **kwargs)
  # skips __init__: a lazy tensor holds a recipe, _lazy = (op, kwargs, inputs), and no data (_buf) until lazy.realize runs it
  out = Tensor.__new__(Tensor)
  out._buf = None
  out._lazy = (op, kwargs, [p if p._buf is None else p._buf for p in parents])
  out._shape = tuple(op.out_shape(*[tuple(p.shape) for p in parents], **kwargs))
  out._dtype = dtype if xp.is_float(dtype) else xp.float32  # Tensor() makes ints and bools float32
  out.device = device
  out.grad = None
  out.requires_grad, out._ctx = False, None
  if grad_enabled() and fn.differentiable and any(op.needs_grad):
    out.requires_grad = True
    out._ctx = op
  return out


def _broadcast(tensors, shape=()):
  """Expands only tensors that need a gradient, since Expand's backward sums it back; constants broadcast free."""
  shape = np.broadcast_shapes(shape, *(t.shape for t in tensors))
  out = []
  for t in tensors:
    needs_expand = grad_enabled() and t.requires_grad and t.shape != shape
    out.append(t.expand(shape) if needs_expand else t)
  return out


# every node `root` depends on, each placed after its inputs; inputs(node) lists the inputs to follow
def toposort(root, inputs):
  order, seen, stack = [], set(), [(root, False)]
  while stack:  # an explicit stack, so a deep graph can't hit Python's recursion limit
    node, inputs_done = stack.pop()
    if inputs_done:
      order.append(node)
    elif node not in seen:
      seen.add(node)
      stack.append((node, True))  # comes back off the stack after all its inputs
      stack.extend((x, False) for x in inputs(node))
  return order


class Tensor:
  """An n-dimensional array on a device ("cpu", "metal", "cuda") that records its ops for reverse-mode autodiff."""
  __array_ufunc__ = None  # makes np.float32(2) * t call t.__rmul__, not build an object array that drops the graph

  def __init__(self, data, *, requires_grad=False, device="cpu"):
    self.data = _to_array(data, device)
    self.device = device
    self.requires_grad = requires_grad and grad_enabled()
    self.grad = None
    self._ctx = None  # the op that made this tensor, which backward() calls (PyTorch's grad_fn)

  @property
  def data(self):
    """The backend array; reading it realizes the tensor."""
    if self._buf is None:
      self.realize()
    return self._buf

  @data.setter
  def data(self, array):
    self._buf, self._lazy = array, None

  def realize(self):
    """Computes this tensor by running every recorded op it depends on once, elementwise chains as one fused call. Returns self."""
    if self._buf is None:
      lazy.realize(self)  # PyTorch runs each op when it's called, so it has no step like this
    return self

  @property
  def shape(self):
    return self._shape if self._buf is None else self._buf.shape

  @property
  def ndim(self):
    return len(self.shape)

  @property
  def dtype(self):
    return self._dtype if self._buf is None else self._buf.dtype

  @property
  def T(self):
    return self.transpose()

  # read by the graph explorer (serve/api.py)

  @property
  def _op(self):
    return type(self._ctx).__name__.lower() if self._ctx else ''

  def _const(self, x):
    return x if isinstance(x, Tensor) else Tensor(backend.get(self.device).asarray(x, dtype=self.dtype), device=self.device)

  def __add__(self, other):
    return _apply(mlops.Add, *_broadcast([self, self._const(other)]))

  def __radd__(self, other):
    return self + other

  def __mul__(self, other):
    return _apply(mlops.Mul, *_broadcast([self, self._const(other)]))

  def __rmul__(self, other):
    return self * other

  def __neg__(self):
    return self * -1.0

  def __sub__(self, other):
    return self + -self._const(other)

  def __rsub__(self, other):
    return -self + other

  def __truediv__(self, other):
    return self * self._const(other).recip()

  def __rtruediv__(self, other):
    return self.recip() * other

  def __pow__(self, exponent):
    if isinstance(exponent, Tensor):
      # a**b = exp(b * ln a), so the base must be positive
      return (exponent * self.log()).exp()
    return _apply(mlops.Pow, self, c=exponent)

  def __matmul__(self, other):
    return _apply(mlops.Matmul, self, other)

  def __lt__(self, other):
    return _apply(mlops.Less, self, self._const(other))

  def __gt__(self, other):
    return _apply(mlops.Less, self._const(other), self)

  def sum(self, axis=None, keepdims=False):
    """Sum over `axis`, or over every element when `axis` is None."""
    return _apply(mlops.Sum, self, axis=axis, keepdims=keepdims)

  def mean(self, axis=None, keepdims=False):
    """Mean over `axis`, or over every element when `axis` is None."""
    out = self.sum(axis=axis, keepdims=keepdims)
    # from shapes, not .data, so the graph stays lazy
    return out * (math.prod(out.shape) / math.prod(self.shape))

  def max(self, axis=None, keepdims=False):
    return _apply(mlops.Max, self, axis=axis, keepdims=keepdims)

  def min(self, axis=None, keepdims=False):
    return -((-self).max(axis=axis, keepdims=keepdims))

  def reshape(self, *shape):
    """Same data in a new shape; one dim may be -1."""
    return _apply(mlops.Reshape, self, shape=_dims(shape))

  def permute(self, *order):
    return _apply(mlops.Permute, self, order=tuple(d % self.ndim for d in _dims(order)))

  def transpose(self, dim0=-2, dim1=-1):
    """Swap two axes, the last two by default."""
    order = list(range(self.ndim))
    order[dim0], order[dim1] = order[dim1], order[dim0]
    return self.permute(order)

  def expand(self, *shape):
    """Broadcast to `shape`, adding leading dims if needed."""
    shape = _dims(shape)
    missing = len(shape) - self.ndim
    x = self.reshape((1,) * missing + self.shape) if missing > 0 else self
    return _apply(mlops.Expand, x, shape=shape)

  def squeeze(self, axis=None):
    axes = range(self.ndim) if axis is None else [a % self.ndim for a in np.atleast_1d(axis)]
    return self.reshape(tuple(d for i, d in enumerate(self.shape) if not (i in axes and d == 1)))

  def unsqueeze(self, axis):
    axis = axis if axis >= 0 else self.ndim + axis + 1
    return self.reshape(self.shape[:axis] + (1,) + self.shape[axis:])

  def __getitem__(self, key):
    # numpy index arrays must move to the tensor's device
    xp = backend.get(self.device)

    def on_device(k):
      return xp.asarray(k) if isinstance(k, np.ndarray) else k
    key = tuple(map(on_device, key)) if isinstance(key, tuple) else on_device(key)
    return _apply(mlops.Index, self, key=key)

  def im2col(self, kh, kw, stride=1, padding=0, dilation=1):
    """(N, C, H, W) -> (N*OH*OW, C*kh*kw) patch rows, the input to a conv-as-matmul."""
    return _apply(mlops.Im2col, self, kh=kh, kw=kw, stride=stride, padding=padding, dilation=dilation)

  def col2im(self, shape, kh, kw, stride=1, padding=0):
    """Patch rows -> an image of `shape` (N, C, H, W), summing where patches overlap."""
    return _apply(mlops.Col2im, self, shape=shape, kh=kh, kw=kw, stride=stride, padding=padding)

  def cast(self, dtype):
    """Convert to `dtype` ("float32", "bfloat16", ...); the gradient comes back in the old dtype."""
    return _apply(mlops.Cast, self, dtype=backend.get(self.device).dtype(dtype))

  def exp(self):
    """Elementwise `e ** x`."""
    return _apply(mlops.Exp, self)

  def log(self):
    return _apply(mlops.Log, self)

  def recip(self):
    return _apply(mlops.Recip, self)

  def sigmoid(self):
    return _apply(mlops.Sigmoid, self)

  def relu(self):
    return where(self > 0, self, 0.0)

  def tanh(self):
    return 2.0 * (2.0 * self).sigmoid() - 1.0

  def abs(self):
    return where(self < 0, -self, self)

  def clamp(self, min_val=None, max_val=None):
    out = self
    if min_val is not None:
      out = where(out < min_val, min_val, out)
    if max_val is not None:
      out = where(out > max_val, max_val, out)
    return out

  def backward(self, keep_grads=False):
    """Backpropagate from this scalar, filling `.grad` on every leaf (and intermediates if `keep_grads`)."""
    assert self.data.size == 1, "backward() only works on scalar tensors - call .sum() or .mean() first"
    assert self.requires_grad, "nothing this tensor depends on has requires_grad=True, so backward() has no gradients to compute"

    def parents_needing_grad(node):
      return [p for p in node._ctx.parents if p.requires_grad] if node._ctx else []

    self.grad = backend.get(self.device).ones_like(self.data)  # d(self)/d(self) = 1
    # from the output back to the inputs: each node hands its gradient to its parents
    for node in reversed(toposort(self, parents_needing_grad)):
      if node._ctx is None or node.grad is None:
        continue
      if _profiler is None:
        grads = node._ctx.backward(node.grad)
      else:
        grads = _profiler.time(type(node._ctx).__name__ + " backward", node.device, node._ctx.backward, node.grad)
      # free intermediate grads once passed on, so a second backward() starts clean
      if not keep_grads:
        node.grad = None
      for parent, grad in zip(node._ctx.parents, grads):
        if grad is not None and parent.requires_grad:
          # never +=: Add hands one grad array to both parents
          parent.grad = grad if parent.grad is None else parent.grad + grad

  def zero_grad(self):
    self.grad = None

  def detach(self):
    """Return a tensor sharing this data but cut out of the graph."""
    return Tensor(self.data, device=self.device)

  def to(self, device=None, dtype=None):
    """This tensor outside the graph, on `device` in `dtype` ("bfloat16", ...); None keeps the current one."""
    device = device or self.device
    data = self.data if device == self.device else backend.get(device).asarray(self.numpy())
    if dtype is not None:
      data = data.astype(backend.get(device).dtype(dtype))
    return Tensor(data, device=device, requires_grad=self.requires_grad)

  def numpy(self):
    """The data as a NumPy array on the host (a copy)."""
    return backend.get(self.device).to_numpy(self.data)

  def item(self):
    return self.data.item()

  def __repr__(self):
    return f"Tensor(data={self.data}, grad={self.grad})"

  def __len__(self):
    return self.shape[0]

  def __float__(self):
    return float(self.data.item())


def where(cond, x, y):
  """Elementwise `x if cond else y`. `cond` is a mask and gets no gradient."""
  ref = x if isinstance(x, Tensor) else y
  cond = cond if isinstance(cond, Tensor) else Tensor(backend.get(ref.device).asarray(cond), device=ref.device)
  x, y = _broadcast([ref._const(x), ref._const(y)], cond.shape)
  return _apply(mlops.Where, x, y, cond)


def cat(tensors, axis=0):
  """Concatenate tensors along an existing axis."""
  return _apply(mlops.Cat, *tensors, axis=axis)


def stack(tensors, axis=0):
  """Stack tensors along a new axis."""
  return cat([t.unsqueeze(axis) for t in tensors], axis=axis)
