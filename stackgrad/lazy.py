import functools
import math

from . import backend, mlops
from . import tensor as T  # tensor.py imports this file too; that works because nothing here reads T until a graph runs

# PyTorch runs each op the moment you call it. stackgrad records ops instead (tensor.py's _apply) and runs them here, when
# something reads a value. Seeing the whole graph first lets a chain of elementwise ops run as one compiled call.

# elementwise ops, plus reshapes and broadcasts
FUSABLE = {mlops.Recip, mlops.Exp, mlops.Log, mlops.Sigmoid, mlops.Pow, mlops.Cast, mlops.Add, mlops.Mul, mlops.Where, mlops.Less,
           mlops.Expand, mlops.Reshape}


def fusable(node):
  # an autograd record keeps its forward's arrays for backward, which a compiled trace can't hand back; the profiler times each op;
  # below 2^16 elements (a decode step's 8 x 1024) there's no memory traffic to save, and the fused call's Python costs more
  op, _, _ = node._lazy
  return node._ctx is None and T._profiler is None and type(op) in FUSABLE and math.prod(node._shape) >= 1 << 16


def realize(root):
  """Runs every recorded op `root` depends on, once, inputs first, and stores each result in its tensor."""
  def unrealized_inputs(node):
    _, _, inputs = node._lazy
    return [x for x in inputs if isinstance(x, T.Tensor) and x._buf is None]
  order = T.toposort(root, unrealized_inputs)

  # consecutive fusable nodes share a run, which becomes one compiled call; every other node is a run of its own
  runs, run_of = [], {}
  for node in order:
    if not (runs and fusable(node) and fusable(runs[-1][-1])):
      runs.append([])
    runs[-1].append(node)
    run_of[node] = len(runs)

  # a run returns only what the caller or a later run reads; the rest keep _lazy, so reading one later recomputes it.
  # ids, not tensors: a set of tensors would hold every buffer in it until this function returns
  needed = {id(root)}
  for node in order:
    _, _, inputs = node._lazy
    needed.update(id(x) for x in inputs if isinstance(x, T.Tensor) and run_of.get(x) != run_of[node])
  del order, run_of  # holding the graph here kept every intermediate buffer alive until realize returned

  for i, run in enumerate(runs):
    runs[i] = None  # a buffer goes as soon as its last reader has run and dropped its _lazy
    if len(run) > 1:
      realize_fused(run, [node for node in run if id(node) in needed])
    else:
      realize_one(run[0])


def realize_one(node):
  op, kwargs, inputs = node._lazy
  args = [x._buf if isinstance(x, T.Tensor) else x for x in inputs]
  if T._profiler is None:
    out = op.forward(*args, **kwargs)
  else:
    out = T._profiler.time(type(op).__name__, node.device, op.forward, *args, **kwargs)
  store(node, out)


# runs 2+ fusable nodes as one call of the compiled function for their structure, and stores only `outs`
def realize_fused(run, outs):
  position = {node: k for k, node in enumerate(run)}
  outside, ops = [], []  # outside: input arrays that come from before the run
  for node in run:
    op, kwargs, inputs = node._lazy
    sources = tuple(position.get(x) if isinstance(x, T.Tensor) else None for x in inputs)  # an input's place in the run, None if outside
    outside += [x._buf if isinstance(x, T.Tensor) else x for x, s in zip(inputs, sources) if s is None]
    ops.append((type(op), tuple(kwargs.items()), sources, node._dtype))
  fn = fused(run[0].device, tuple(ops), tuple(position[node] for node in outs))
  for node, out in zip(outs, fn(*outside)):
    store(node, out)


# cached by structure, so a decode step that rebuilds the same graph reuses one function, which mx.compile traces once per shape
@functools.lru_cache(maxsize=1024)
def fused(device, ops, outs):
  xp = backend.get(device)

  def chain(*outside):
    outside, results = iter(outside), []
    for op, kwargs, sources, dtype in ops:
      args = [next(outside) if s is None else results[s] for s in sources]
      out = op(xp).forward(*args, **dict(kwargs))
      results.append(out if out.dtype == dtype else T._to_array(out, device))
    return [results[k] for k in outs]
  return xp.fuse(chain)


def store(node, out):
  if out.dtype != node._dtype:
    out = T._to_array(out, node.device)  # ints and bools become float32, as in Tensor()
  # later ops were built on the recorded shape and dtype
  assert tuple(out.shape) == node._shape and out.dtype == node._dtype, \
      f"{type(node._lazy[0]).__name__} recorded {node._shape} {node._dtype} but computed {tuple(out.shape)} {out.dtype}"
  node.data = out  # drops _lazy, so inputs nothing else holds can be freed
