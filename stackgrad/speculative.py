import numpy as np

from .attention import KVCache
from .tensor import no_grad

# A big model reads ten tokens in one pass almost as fast as one, but can only write one per pass. So a small draft model
# writes k tokens, and the big target model reads them all at once and keeps the ones it agrees with. The rule for keeping
# them makes the output exactly what the target alone would have written, only sooner.


class _Reader:
  """A model and its KV caches: feed it tokens, get the probabilities of what comes next."""
  def __init__(self, model, temperature):
    self.model, self.temperature = model, temperature
    self.caches = [KVCache() for _ in model.blocks]

  def read(self, tokens, last=1):
    """Reads `tokens` and returns next-token probabilities (last, V) after each of the final `last` of them."""
    h = self.model.hidden(np.array([tokens]), self.caches)
    logits = self.model.project(h[:, -last:])[0].numpy().astype(np.float64)
    if self.temperature == 0:  # greedy: all the probability on the best token
      return np.eye(logits.shape[-1])[logits.argmax(axis=-1)]
    z = logits / self.temperature
    p = np.exp(z - z.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)

  def forget(self, n):
    """Drops the last n tokens read. Their cache slots stay, and the next tokens overwrite them."""
    for cache in self.caches:
      cache.n -= n


def _draw(p):
  """One token id, drawn from weights that need not sum to 1."""
  token = np.searchsorted(np.cumsum(p), np.random.rand() * p.sum(), side="right")
  return min(int(token), len(p) - 1)


def _propose(draft, unread, k):
  """The draft writes k tokens. Returns them and the distribution each was drawn from."""
  tokens, probs = [], []
  for _ in range(k):
    p = draft.read(unread)[0]
    tokens.append(_draw(p))
    probs.append(p)
    unread = [tokens[-1]]
  return tokens, probs


def _accept(proposed, draft_probs, target_probs):
  """How many proposed tokens to keep, and the target's own token to put after them."""
  for i, token in enumerate(proposed):
    p, q = target_probs[i], draft_probs[i]
    # the draft picks this token with probability q. Keeping it p / q of the time leaves it with probability p
    if np.random.rand() >= min(1.0, p[token] / q[token]):
      # where the target wanted more than the draft gave, p - q is what's missing: draw the replacement from that
      return i, _draw(np.maximum(p - q, 0.0))
  return len(proposed), _draw(target_probs[-1])  # all kept, and the target's last distribution gives one more for free


def speculative_generate(target, draft, ids, max_new, k=4, temperature=0.0, eos_id=None):
  """Up to max_new target tokens after ids, draft proposing k at a time; returns (tokens, proposed, accepted)."""
  assert len(ids) + max_new + k + 1 <= target.context_length, "prompt + new tokens exceed context_length"
  target, draft = _Reader(target, temperature), _Reader(draft, temperature)
  out, n_proposed, n_accepted = [], 0, 0
  with no_grad():
    if len(ids) > 1:
      target.read(ids[:-1])
      draft.read(ids[:-1])
    target_unread, draft_unread = [ids[-1]], [ids[-1]]  # chosen tokens each model has yet to read

    while len(out) < max_new:
      proposed, draft_probs = _propose(draft, draft_unread, k)
      target_probs = target.read(target_unread + proposed, last=k + 1)
      kept, extra = _accept(proposed, draft_probs, target_probs)
      n_proposed += k
      n_accepted += kept

      # the target read all k proposals. The draft never read the last one it wrote
      target.forget(k - kept)
      target_unread = [extra]
      if kept == k:
        draft_unread = [proposed[-1], extra]
      else:
        draft.forget(k - 1 - kept)
        draft_unread = [extra]

      new = proposed[:kept] + [extra]
      if eos_id is not None and eos_id in new:
        out += new[:new.index(eos_id)]
        break
      out += new
  return out[:max_new], n_proposed, n_accepted
