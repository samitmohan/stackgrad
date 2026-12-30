import numpy as np

from . import backend


def sample(logits, temperature=1.0, top_k=None, top_p=None):
  """One token id per row of logits (B, V); temperature=0 is greedy, top_k and top_p filter first."""
  if temperature == 0:
    return logits.argmax(axis=-1)
  logits = logits / temperature  # below 1 sharpens the distribution, above 1 flattens it
  if top_k is not None:
    logits = keep_top_k(logits, top_k)
  probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
  probs /= probs.sum(axis=-1, keepdims=True)
  if top_p is not None:
    probs = np.stack([keep_top_p(row, top_p) for row in probs])
    probs /= probs.sum(axis=-1, keepdims=True)
  return np.array([np.random.choice(len(p), p=p) for p in probs])


def keep_top_k(logits, k):
  """Rules out every token but the k best of each row."""
  kth_best = np.sort(logits, axis=-1)[:, -k][:, None]
  return np.where(logits < kth_best, -np.inf, logits)


def keep_top_p(probs, top_p):
  """Zeroes all but the smallest set of tokens that holds top_p of the probability: few when the model is sure, many when not."""
  # all the tokens under (1 - top_p) / V together sum to under 1 - top_p, so they can't be needed: sort only the others
  candidates = np.flatnonzero(probs >= (1 - top_p) / len(probs))
  candidates = candidates[np.argsort(-probs[candidates])]
  before = np.cumsum(probs[candidates]) - probs[candidates]  # what the likelier tokens already add up to
  keep = candidates[before < top_p]
  out = np.zeros_like(probs)
  out[keep] = probs[keep]
  return out


def sample_on_device(logits, temperature=1.0):
  """sample() without top-k or top-p, run where the Tensor of logits lives, so only B ids reach the host."""
  xp = backend.get(logits.device)
  z = logits.data.astype(xp.float32)
  if temperature == 0:
    return xp.to_numpy(z.argmax(axis=-1))
  z = z / temperature
  cdf = xp.cumsum(xp.exp(z - z.max(axis=-1, keepdims=True)), axis=-1)
  u = xp.asarray(np.random.rand(len(z), 1).astype(np.float32)) * cdf[:, -1:]
  # first crossing, not a count of cdf < u: a parallel float32 cumsum dips. u < cdf[-1], so one exists
  return xp.to_numpy((cdf >= u).argmax(axis=-1))


def beam_search(next_log_probs, start, width, max_new, eos_id=None, length_penalty=1.0):
  """Keeps the `width` likeliest sequences at every step. next_log_probs(list of sequences) -> (n, V)."""
  # greedy commits to the best next token and can walk past a better sentence. This keeps several options open
  def score(beam):
    tokens, log_prob = beam
    return log_prob / max(len(tokens) - len(start), 1) ** length_penalty  # a longer sequence has a lower product

  beams, finished = [(list(start), 0.0)], []
  for _ in range(max_new):
    if not beams:  # every one of them ended
      break
    log_probs = next_log_probs([tokens for tokens, _ in beams])
    totals = log_probs + np.array([[total] for _, total in beams])
    best = np.argsort(-totals, axis=None, kind="stable")[:2 * width]  # twice as many, as up to `width` may end in eos
    extended = [(beams[i // totals.shape[1]][0] + [int(i % totals.shape[1])], float(totals.flat[i])) for i in best]
    finished += [b for b in extended if b[0][-1] == eos_id]
    beams = [b for b in extended if b[0][-1] != eos_id][:width]
  return max(finished + beams, key=score)[0]
