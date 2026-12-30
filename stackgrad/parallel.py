import numpy as np

# Training on many GPUs, acted out on one CPU: a list with one array per worker stands in for the devices, and copying
# between list entries stands in for the network. The arithmetic, and the bytes each worker sends, are the real ones.


def ring_all_reduce(arrays):
  """Every worker ends with the sum of all arrays. Returns (results, bytes each worker sent)."""
  # sending everything to one worker would make its link the bottleneck. In a ring every link carries the same small
  # piece at every step, so the bytes per worker stay under 2x the array however many workers there are
  n = len(arrays)
  pieces = [np.array_split(a.reshape(-1).copy(), n) for a in arrays]  # pieces[worker][piece]
  sent = 0

  # 1. each piece goes around the ring collecting every worker's part: after n - 1 steps, worker w holds piece w + 1 in full
  for step in range(n - 1):
    moving = [(w, (w - step) % n) for w in range(n)]
    messages = [pieces[w][p].copy() for w, p in moving]  # all workers send at the same moment
    for (w, p), message in zip(moving, messages):
      pieces[(w + 1) % n][p] += message
    sent += messages[0].nbytes
  # 2. the finished pieces go around once more, now copied and not added
  for step in range(n - 1):
    moving = [(w, (w + 1 - step) % n) for w in range(n)]
    messages = [pieces[w][p].copy() for w, p in moving]
    for (w, p), message in zip(moving, messages):
      pieces[(w + 1) % n][p][:] = message
    sent += messages[0].nbytes
  return [np.concatenate(p).reshape(arrays[0].shape) for p in pieces], sent


def data_parallel_gradients(weights, loss_fn, x, y, n_workers):
  """Each worker runs loss_fn(x, y) on its slice of the batch, then they average gradients. Equals one big batch."""
  worker_grads = []
  for x_part, y_part in zip(np.split(x, n_workers), np.split(y, n_workers)):  # equal slices, so a plain average is right
    for p in weights:
      p.grad = None
    loss_fn(x_part, y_part).backward()
    worker_grads.append([p.grad for p in weights])
  return [ring_all_reduce(list(grads))[0][0] / n_workers for grads in zip(*worker_grads)]


def column_parallel(x, W, n_workers):
  """Tensor parallelism, x @ W with W cut by output: every worker sees all of x and makes some of the output columns."""
  return [x @ part for part in np.array_split(W, n_workers, axis=1)]


def row_parallel(x_parts, W):
  """x @ W with W cut by input: each worker holds some of x's columns, and their partial sums are added up."""
  edges = np.cumsum([x.shape[1] for x in x_parts])[:-1]
  partial = [x @ part for x, part in zip(x_parts, np.split(W, edges, axis=0))]
  return ring_all_reduce(partial)[0]


def tensor_parallel_mlp(x, W1, W2, n_workers):
  """relu(x @ W1) @ W2 on n workers. Cutting W1 by output and W2 by input leaves a single exchange, at the end."""
  hidden = [np.maximum(h, 0) for h in column_parallel(x, W1, n_workers)]
  return row_parallel(hidden, W2)[0]


class ZeroAdam:
  """ZeRO stage 1: each worker keeps Adam's state for its own share of the weights, updates it, and sends the result out."""
  # plain data parallelism keeps n identical copies of that state, twice the size of the weights each
  def __init__(self, n_params, n_workers, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
    self.shares = np.array_split(np.arange(n_params), n_workers)
    self.m = [np.zeros(len(s), np.float32) for s in self.shares]
    self.v = [np.zeros(len(s), np.float32) for s in self.shares]
    self.lr, self.betas, self.eps, self.t = lr, betas, eps, 0

  def step(self, weights, grads):
    """weights and grads are flat arrays, grads already averaged over workers. Returns the new weights every worker gets."""
    self.t += 1
    b1, b2 = self.betas
    updated = []
    for worker, share in enumerate(self.shares):
      g = grads[share]
      self.m[worker] = b1 * self.m[worker] + (1 - b1) * g
      self.v[worker] = b2 * self.v[worker] + (1 - b2) * g * g
      m_hat, v_hat = self.m[worker] / (1 - b1 ** self.t), self.v[worker] / (1 - b2 ** self.t)
      updated.append(weights[share] - self.lr * m_hat / (np.sqrt(v_hat) + self.eps))
    return np.concatenate(updated)  # an all-gather
