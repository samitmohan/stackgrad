import math

import numpy as np

from . import backend


class Optimizer:
  per_weight = ()  # names of the lists that hold one array per weight

  def __init__(self, params, lr=1e-3, weight_decay=0.0):
    self.params = list(params)
    self.lr = lr
    self.weight_decay = weight_decay

  def zero_grad(self):
    for p in self.params:
      p.grad = None

  def step(self):
    raise NotImplementedError

  def state_dict(self):
    """What a resumed run needs: Adam that restarts with empty averages takes a few wild steps."""
    xp = backend.get(self.params[0].device)
    state = {"t": np.array(getattr(self, "t", 0))}
    for name in self.per_weight:
      state.update({f"{name}.{i}": xp.to_numpy(value) for i, value in enumerate(getattr(self, name)) if not isinstance(value, float)})
    return state

  def load_state_dict(self, state):
    self.t = int(state["t"])
    for name in self.per_weight:
      values = getattr(self, name)
      for i, p in enumerate(self.params):
        if f"{name}.{i}" in state:  # a weight that never got a gradient has none
          values[i] = backend.get(p.device).asarray(state[f"{name}.{i}"])

  def _realize(self, *state):
    # lazy backends (MLX) realize here, so the next step's graph starts from arrays
    backend.get(self.params[0].device).realize(*[p.data for p in self.params], *state)


class SGD(Optimizer):
  """Stochastic gradient descent with optional momentum and weight decay."""
  per_weight = ("velocities",)

  def __init__(self, params, lr=1e-3, momentum=0.0, weight_decay=0.0):
    super().__init__(params, lr, weight_decay)
    self.momentum = momentum
    self.velocities = [0.0] * len(self.params)  # a scalar 0 broadcasts on any backend

  def step(self):
    for i, p in enumerate(self.params):
      if not p.requires_grad or p.grad is None:
        continue
      grad = p.grad
      if self.weight_decay:
        grad = grad + self.weight_decay * p.data
      self.velocities[i] = self.momentum * self.velocities[i] + grad
      p.data = p.data - self.lr * self.velocities[i]
    self._realize(*self.velocities)


class Adam(Optimizer):
  """Adam optimizer with bias-corrected first and second moment estimates."""
  per_weight = ("m", "v")

  def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
    super().__init__(params, lr, weight_decay)
    self.beta1, self.beta2 = betas
    self.eps = eps
    self.t = 0
    self.m = [0.0] * len(self.params)  # a scalar 0 broadcasts on any backend
    self.v = [0.0] * len(self.params)

  def step(self):
    self.t += 1
    for i, p in enumerate(self.params):
      if not p.requires_grad or p.grad is None:
        continue
      grad = p.grad
      if self.weight_decay:
        grad = grad + self.weight_decay * p.data
      self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad
      self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (grad * grad)
      m_hat = self.m[i] / (1 - self.beta1 ** self.t)
      v_hat = self.v[i] / (1 - self.beta2 ** self.t)
      p.data = p.data - self.lr * m_hat / (v_hat ** 0.5 + self.eps)
    self._realize(*self.m, *self.v)


class AdamW(Adam):
  """Adam with decoupled weight decay: shrink the weights instead of adding wd * p to the gradient."""
  def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
    super().__init__(params, lr, betas, eps, weight_decay=0.0)
    self.decay = weight_decay

  def step(self):
    for p in self.params:
      if p.requires_grad and p.grad is not None:
        p.data = p.data * (1 - self.lr * self.decay)
    super().step()


def cosine_lr(step, max_lr, min_lr, warmup_steps, total_steps):
  """Linear warmup to max_lr, cosine decay to min_lr at total_steps, then flat."""
  if step < warmup_steps:
    return max_lr * step / warmup_steps
  if step > total_steps:
    return min_lr
  progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)  # warmup == total: the last step is the peak
  return min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (max_lr - min_lr)


def cosine_restarts_lr(step, max_lr, min_lr, first_cycle, cycle_mult=2):
  """Cosine decay that jumps back to max_lr and starts over, each cycle cycle_mult times longer (SGDR)."""
  cycle = first_cycle
  while step >= cycle:
    step -= cycle
    cycle *= cycle_mult
  return min_lr + 0.5 * (1 + math.cos(math.pi * step / cycle)) * (max_lr - min_lr)


def clip_grad_norm(params, max_norm):
  """Clip gradient norm across all parameters (like torch.nn.utils.clip_grad_norm_)."""
  # one device sum and one host sync, not one per parameter
  total_norm = float(sum((p.grad * p.grad).sum() for p in params if p.grad is not None)) ** 0.5
  if total_norm > max_norm:
    scale = max_norm / (total_norm + 1e-12)
    for p in params:
      if p.grad is not None:
        p.grad = p.grad * scale
  return total_norm


class LossScaler:
  """Dynamic loss scaling for autocast("float16"): halve on overflow, double after `interval` clean steps."""
  def __init__(self, scale=2.0 ** 15, interval=1000):
    self.scale, self.interval, self.clean = scale, interval, 0

  def unscale(self, params):
    """Divide every gradient by the scale. Returns False, and halves the scale, if any of them overflowed."""
    total = float(sum((p.grad * p.grad).sum() for p in params if p.grad is not None))
    if not math.isfinite(total):
      self.scale, self.clean = self.scale / 2, 0
      return False
    for p in params:
      if p.grad is not None:
        p.grad = p.grad / self.scale
    self.clean += 1
    if self.clean % self.interval == 0:
      self.scale *= 2
    return True
