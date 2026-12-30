import math
from collections import Counter

import numpy as np
import regex

from .search import words

# --- was the right passage found? `ranked` lists document ids, best first; `relevant` is the set of right ones ---


def recall_at_k(ranked, relevant, k):
  """The share of the right documents that made the first k. In RAG, what this misses the model never sees."""
  return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def reciprocal_rank(ranked, relevant):
  """1 if the first result is right, 1/2 if the second is the first right one, and so on. Its mean over queries is MRR."""
  return next((1 / (i + 1) for i, doc in enumerate(ranked) if doc in relevant), 0.0)


def average_precision(ranked, relevant):
  """Precision measured at each right document, averaged. Its mean over queries is MAP."""
  hits, total = 0, 0.0
  for i, doc in enumerate(ranked):
    if doc in relevant:
      hits += 1
      total += hits / (i + 1)
  return total / len(relevant)


def ndcg_at_k(ranked, gains, k):
  """For graded relevance ({doc: gain}): gain is worth less further down, and 1 is the best order possible."""
  def discounted(values):
    return sum(g / math.log2(i + 2) for i, g in enumerate(values))
  best = discounted(sorted(gains.values(), reverse=True)[:k])
  return discounted(gains.get(doc, 0) for doc in ranked[:k]) / best if best else 0.0


# --- does the text match a reference? These count shared words, so they miss a correct paraphrase ---

def _ngrams(tokens, n):
  return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def bleu(candidate, references, max_n=4):
  """How many of the candidate's n-grams appear in a reference, as the geometric mean over n = 1 .. max_n."""
  tokens, refs = words(candidate), [words(r) for r in references]
  log_precision = 0.0
  for n in range(1, max_n + 1):
    ours, allowed = _ngrams(tokens, n), Counter()
    for ref in refs:
      allowed |= _ngrams(ref, n)
    matched = sum((ours & allowed).values())  # clipped to the reference's count, or "the the the" would score 1
    if matched == 0:
      return 0.0
    log_precision += math.log(matched / sum(ours.values())) / max_n
  closest = min((len(r) for r in refs), key=lambda length: (abs(length - len(tokens)), length))
  brevity = min(1.0, math.exp(1 - closest / len(tokens)))  # precision alone would reward saying one sure word
  return brevity * math.exp(log_precision)


def rouge_n(candidate, reference, n=1):
  """F1 of shared n-grams. ROUGE is for summaries, where leaving something out is the usual mistake."""
  ours, theirs = _ngrams(words(candidate), n), _ngrams(words(reference), n)
  return _f1(sum((ours & theirs).values()), sum(ours.values()), sum(theirs.values()))


def rouge_l(candidate, reference):
  """F1 of the longest common subsequence: the words both share in the same order, gaps allowed."""
  a, b = words(candidate), words(reference)
  longest = np.zeros((len(a) + 1, len(b) + 1), int)
  for i, x in enumerate(a):
    for j, y in enumerate(b):
      longest[i + 1, j + 1] = longest[i, j] + 1 if x == y else max(longest[i, j + 1], longest[i + 1, j])
  return _f1(longest[-1, -1], len(a), len(b))


def _f1(shared, n_ours, n_theirs):
  return float(2 * shared / (n_ours + n_theirs)) if n_ours + n_theirs else 0.0


# --- is a RAG answer backed by its passages? ---

def check_citations(answer, passages, min_overlap=0.5):
  """For each sentence: "ok", "uncited", "no such passage", or "unsupported" when it shares too few words with what it cites."""
  # shortcut: word overlap can't tell "rose" from "fell"; use an entailment model or an LLM judge when that matters
  small = {"the", "a", "an", "of", "in", "on", "to", "and", "is", "was", "are", "were", "it", "by", "for", "with", "as", "at"}
  verdicts = []
  for sentence in regex.split(r"(?<=[.!?\]])\s+(?=[A-Z])", answer.strip()):
    cited = [int(n) for n in regex.findall(r"\[(\d+)\]", sentence)]
    claim = set(words(regex.sub(r"\[\d+\]", "", sentence))) - small
    if not cited:
      verdict = "uncited"
    elif any(not 1 <= n <= len(passages) for n in cited):
      verdict = "no such passage"
    else:
      evidence = {w for n in cited for w in words(passages[n - 1])}
      verdict = "ok" if len(claim & evidence) >= min_overlap * len(claim) else "unsupported"
    verdicts.append((sentence, verdict))
  return verdicts


def faithfulness(answer, passages):
  """The share of sentences that cite a passage which supports them."""
  verdicts = check_citations(answer, passages)
  return sum(v == "ok" for _, v in verdicts) / len(verdicts)
