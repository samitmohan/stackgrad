import numpy as np

from .. import backend
from ..attention import KVCache
from ..tensor import Tensor, no_grad


class StackgradRunner:
  """The scheduler's view of the model: prefill one sequence, decode the batch over left-padded KV caches."""
  def __init__(self, model, prefix_cache=None):
    self.model, self.prefix_cache = model, prefix_cache
    self.context_length = model.context_length
    self.caches = {}  # seq_id -> one KVCache per layer, for sequences outside the batch
    self.batch = ()      # the seq_ids decoding together
    self.batched = None  # their caches, padded and stacked
    self.pad = None      # how much padding each row has

  def prefill(self, seq_id, tokens):
    """Reads the whole prompt. Returns the logits (V,) for the token after it."""
    n_layers = len(self.model.blocks)
    with no_grad():
      if self.prefix_cache:
        caches = self.prefix_cache.lookup(tokens, n_layers)
      else:
        caches = [KVCache() for _ in range(n_layers)]
      unread = tokens[caches[0].n:]
      h = self.model.hidden(np.array([unread]), caches)
      if self.prefix_cache:
        self.prefix_cache.store(tokens, caches)
      self.caches[seq_id] = caches
      return self.model.project(h[:, -1])[0].numpy()  # last position only: the other logits go unread

  def decode(self, seq_ids, tokens):
    """Reads one new token per sequence. Returns the logits (len(seq_ids), V) for the ones after."""
    # shortcut: a membership change copies every live cache twice (split, pad); paged attention over block tables avoids it
    if tuple(seq_ids) != self.batch:
      self._split()
      self._join(seq_ids)
    pad = self.pad if self.pad.any() else None
    with no_grad():
      logits = self.model(np.array(tokens)[:, None], self.batched, pad)
      return logits[:, -1].numpy()

  def release(self, seq_id):
    if seq_id in self.batch:
      self._split()
    self.caches.pop(seq_id, None)

  def _join(self, seq_ids):
    """Stacks the sequences' caches into one batch, the shorter ones padded on the left so all of them end together."""
    rows = [self.caches.pop(s) for s in seq_ids]  # rows[sequence][layer]
    lengths = np.array([row[0].n for row in rows])
    longest = int(lengths.max())
    self.pad = longest - lengths
    device = rows[0][0].k.device
    xp = backend.get(device)

    def stacked(buffers):
      padded = []
      for buffer, n, pad in zip(buffers, lengths.tolist(), self.pad.tolist()):
        padded.append(xp.pad(buffer.data[:, :, :n], ((0, 0), (0, 0), (pad, 0), (0, 0))))
      return Tensor(xp.concatenate(padded), device=device)

    self.batched = [KVCache(stacked([c.k for c in layer]), stacked([c.v for c in layer]), longest) for layer in zip(*rows)]
    self.batch = tuple(seq_ids)

  def _split(self):
    """The inverse of _join: gives each sequence its own caches back, without the padding."""
    for row, seq_id in enumerate(self.batch):
      pad = int(self.pad[row])

      def own_part(buffer, n, row=row, pad=pad):
        return Tensor(buffer.data[row:row + 1, :, pad:n], device=buffer.device)
      self.caches[seq_id] = [KVCache(own_part(c.k, c.n), own_part(c.v, c.n), c.n - pad) for c in self.batched]
    self.batch, self.batched, self.pad = (), None, None
