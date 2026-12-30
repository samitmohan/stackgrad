import numpy as np

from .layers import Linear
from .module import Module
from .tensor import cat, stack

# A recurrent network reads a sequence one step at a time and carries a hidden state forward. The same weights are used at
# every step, so backward multiplies by them once per step: that product shrinks or explodes, and gates are the fix.


class RNN(Module):
  """h = tanh(W x + U h). Reads (B, T, D), returns every hidden state (B, T, H) and the last one."""
  parts = 1  # how many (B, H) pieces one step needs from its Linear: the gated versions below need more

  def __init__(self, input_size, hidden_size):
    super().__init__()
    self.hidden_size = hidden_size
    self.linear = Linear(input_size + hidden_size, self.parts * hidden_size, init="xavier")  # W and U side by side

  def initial_state(self, x):
    return x._const(np.zeros((x.shape[0], self.hidden_size), np.float32))

  def step(self, x, h):
    return self.linear(cat([x, h], axis=-1)).tanh()

  def output(self, state):
    return state

  def forward(self, x, state=None):
    state = self.initial_state(x) if state is None else state
    outputs = []
    for t in range(x.shape[1]):
      state = self.step(x[:, t], state)
      outputs.append(self.output(state))
    return stack(outputs, axis=1), state


class LSTM(RNN):
  """Adds a cell state that is only scaled and added to, so its gradient survives many steps. The state is (h, c)."""
  parts = 4

  def __init__(self, input_size, hidden_size):
    super().__init__(input_size, hidden_size)
    self.linear.bias.data[:hidden_size] = 1.0  # start by remembering: a forget gate near 1

  def initial_state(self, x):
    return super().initial_state(x), super().initial_state(x)

  def step(self, x, state):
    h, c = state
    H = self.hidden_size
    gates = self.linear(cat([x, h], axis=-1))
    forget = gates[:, :H].sigmoid()             # how much of the old cell to keep
    write = gates[:, H:2 * H].sigmoid()         # how much of the new value to add
    read = gates[:, 2 * H:3 * H].sigmoid()      # how much of the cell to show
    new_value = gates[:, 3 * H:].tanh()
    c = forget * c + write * new_value
    return read * c.tanh(), c

  def output(self, state):
    return state[0]


class GRU(RNN):
  """An LSTM with one state and two gates: `update` both forgets the old value and writes the new one."""
  parts = 2

  def __init__(self, input_size, hidden_size):
    super().__init__(input_size, hidden_size)
    self.candidate = Linear(input_size + hidden_size, hidden_size, init="xavier")

  def step(self, x, h):
    H = self.hidden_size
    gates = self.linear(cat([x, h], axis=-1)).sigmoid()
    update, reset = gates[:, :H], gates[:, H:]
    new_value = self.candidate(cat([x, reset * h], axis=-1)).tanh()
    return (1.0 - update) * h + update * new_value
