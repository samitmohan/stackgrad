import numpy as np

from ..attention import KVCache
from ..tensor import Tensor, cat


class PrefixCache:
  """Remembers the keys and values of prompts it has seen, so a shared start (a system prompt, the chat so far) is read once.

  A token's key and value depend only on the tokens before it. Two prompts that start the same way agree up to where they split.
  """
  def __init__(self, block_size=16, max_blocks=1024):
    self.block_size, self.max_blocks = block_size, max_blocks
    self.blocks = {}  # all tokens up to the block's end -> one (k, v) per layer; a dict keeps the oldest first
    self.hit_tokens = self.total_tokens = 0

  # shortcut: each key holds the whole prefix, so a prompt of n tokens stores n^2 / (2 * block_size) ids; chain hashes past ~10k
  def _keys(self, tokens):
    return [tuple(tokens[:end]) for end in range(self.block_size, len(tokens) + 1, self.block_size)]

  def lookup(self, tokens, n_layers):
    """Caches filled with the longest known prefix of `tokens`; .n says how many tokens that covers."""
    found = []
    for key in self._keys(tokens[:-1]):  # always leave a token to run: its output is what predicts the next one
      if key not in self.blocks:
        break
      self.blocks[key] = self.blocks.pop(key)  # move to the end: recently used
      found.append(self.blocks[key])
    self.total_tokens += len(tokens)
    self.hit_tokens += len(found) * self.block_size
    if not found:
      return [KVCache() for _ in range(n_layers)]
    caches = []
    for layer in range(n_layers):
      k = cat([block[layer][0] for block in found], axis=2)
      v = cat([block[layer][1] for block in found], axis=2)
      caches.append(KVCache(k, v, len(found) * self.block_size))
    return caches

  def store(self, tokens, caches):
    """Saves every full block of a prompt that was just read."""
    for i, key in enumerate(self._keys(tokens)):
      if key not in self.blocks:
        at = slice(i * self.block_size, (i + 1) * self.block_size)
        # copies, because the caches' buffers are written in place as the reply grows
        self.blocks[key] = [(_copy(c.k, at), _copy(c.v, at)) for c in caches]
    while len(self.blocks) > self.max_blocks:
      self.blocks.pop(next(iter(self.blocks)))


def _copy(t, positions):
  return Tensor(np.array(t[:, :, positions].numpy()), device=t.device)
