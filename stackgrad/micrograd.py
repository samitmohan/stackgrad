import itertools
import math
import random

# Start here. All of backpropagation on single numbers, with no arrays, after Karpathy's micrograd. tensor.py and mlops.py do
# exactly this with arrays: a Value becomes a Tensor, and each _backward closure becomes a Function in mlops.py.


class Value:
  """A number that remembers how it was computed, so it can pass its gradient back to the numbers that made it."""
  def __init__(self, data, parents=()):
    self.data = data
    self.grad = 0.0                 # d(final output) / d(this number), filled in by backward()
    self.parents = parents
    self._backward = lambda: None   # hands self.grad to the parents; an input has none

  def __add__(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data + other.data, (self, other))

    def _backward():
      # += and not =: a number used twice (x + x) gets a gradient from each use, and they add up
      self.grad += out.grad
      other.grad += out.grad
    out._backward = _backward
    return out

  def __mul__(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data * other.data, (self, other))

    def _backward():
      # chain rule: d(out)/d(self) is other, times how much the final output moves with out
      self.grad += other.data * out.grad
      other.grad += self.data * out.grad
    out._backward = _backward
    return out

  def __pow__(self, n):
    out = Value(self.data ** n, (self,))

    def _backward():
      self.grad += n * self.data ** (n - 1) * out.grad
    out._backward = _backward
    return out

  def tanh(self):
    out = Value(math.tanh(self.data), (self,))

    def _backward():
      self.grad += (1 - out.data ** 2) * out.grad
    out._backward = _backward
    return out

  def backward(self):
    """Fill in .grad for every number this one was computed from."""
    order, seen = [], set()

    def visit(v):  # a number goes into the order only after all its parents
      if v not in seen:
        seen.add(v)
        for p in v.parents:
          visit(p)
        order.append(v)
    visit(self)

    self.grad = 1.0
    # walking it in reverse, a number's grad is complete (every use has reported back) before it is passed on
    for v in reversed(order):
      v._backward()

  # everything else is built from + * **, so it needs no gradient of its own
  def __neg__(self):
    return self * -1

  def __sub__(self, other):
    return self + -other

  def __truediv__(self, other):
    return self * other ** -1

  def __radd__(self, other):
    return self + other

  def __rsub__(self, other):
    return -self + other

  def __rmul__(self, other):
    return self * other

  def __repr__(self):
    return f"Value({self.data:.4f}, grad={self.grad:.4f})"


class Neuron:
  """tanh(w . x + b), or just w . x + b when linear, so an output can be any number."""
  def __init__(self, n_inputs, linear=False):
    self.w = [Value(random.uniform(-1, 1)) for _ in range(n_inputs)]
    self.b = Value(0.0)
    self.linear = linear

  def __call__(self, x):
    total = sum((w * xi for w, xi in zip(self.w, x)), self.b)
    return total if self.linear else total.tanh()

  def parameters(self):
    return [*self.w, self.b]


class MLP:
  """Layers of neurons, each layer reading the one before it. MLP([2, 8, 1]) maps 2 inputs to 1 output through 8 neurons."""
  def __init__(self, sizes):
    self.layers = []
    for i, (n_in, n_out) in enumerate(itertools.pairwise(sizes)):
      is_last = i == len(sizes) - 2
      self.layers.append([Neuron(n_in, linear=is_last) for _ in range(n_out)])

  def __call__(self, x):
    for layer in self.layers:
      x = [neuron(x) for neuron in layer]
    return x[0] if len(x) == 1 else x

  def parameters(self):
    return [p for layer in self.layers for neuron in layer for p in neuron.parameters()]


def main():
  """Fit y = x^2 with 8 neurons."""
  random.seed(0)
  points = [i / 10 for i in range(-10, 11)]
  net = MLP([1, 8, 1])
  for step in range(201):
    loss = sum((net([x]) - x ** 2) ** 2 for x in points) / len(points)
    for p in net.parameters():
      p.grad = 0.0
    loss.backward()
    for p in net.parameters():
      p.data -= 0.5 * p.grad
    if step % 50 == 0:
      print(f"step {step:3d}  loss {loss.data:.5f}")


if __name__ == "__main__":
  main()
