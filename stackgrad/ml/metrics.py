import numpy as np

# Scoring a model. Labels y are 0 or 1; `scores` are any numbers that rise with confidence, `p` are probabilities.


# --- classification ---

def accuracy(y, predicted):
  return float(np.mean(y == predicted))


def confusion_matrix(y, predicted, n_classes=2):
  """Row = the true class, column = the predicted one, so the diagonal is what went right."""
  return np.bincount(y * n_classes + predicted, minlength=n_classes ** 2).reshape(n_classes, n_classes)


def precision_recall_f1(y, predicted):
  """Precision: how many alarms were real. Recall: how many real cases raised an alarm. F1 is low if either is."""
  (_, false_alarms), (missed, hits) = confusion_matrix(y, predicted)
  precision = hits / max(hits + false_alarms, 1)
  recall = hits / max(hits + missed, 1)
  return float(precision), float(recall), float(2 * precision * recall / max(precision + recall, 1e-12))


def f1_averages(y, predicted, n_classes):
  """Macro F1 counts every class equally; micro F1 counts every row equally, so big classes dominate it."""
  m = confusion_matrix(y, predicted, n_classes)
  hits, false_alarms, missed = m.diagonal(), m.sum(axis=0) - m.diagonal(), m.sum(axis=1) - m.diagonal()

  def f1(tp, fp, fn):
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)
  return {"macro": float(f1(hits, false_alarms, missed).mean()), "micro": float(f1(hits.sum(), false_alarms.sum(), missed.sum()))}


def _counts_per_threshold(y, scores):
  """Hits and false alarms if the alarm threshold sat at each distinct score, from the highest down."""
  order = np.argsort(-scores, kind="stable")
  y, scores = y[order], scores[order]
  last_of_tie = np.append(np.flatnonzero(np.diff(scores)), len(y) - 1)  # equal scores pass a threshold together
  hits = np.cumsum(y)[last_of_tie]
  return hits, last_of_tie + 1 - hits, scores[last_of_tie]


def roc_curve(y, scores):
  """(false alarm rate, hit rate) as the threshold drops."""
  hits, false_alarms, _ = _counts_per_threshold(y, scores)
  return np.append(0, false_alarms) / max((y == 0).sum(), 1), np.append(0, hits) / max(y.sum(), 1)


def roc_auc(y, scores):
  """The chance that a random positive scores above a random negative. 0.5 is guessing."""
  x, height = roc_curve(y, scores)
  return float(((x[1:] - x[:-1]) * (height[1:] + height[:-1]) / 2).sum())


def average_precision(y, scores):
  """Area under precision-recall. Read this one when positives are rare: ROC hides false alarms among many negatives."""
  hits, false_alarms, _ = _counts_per_threshold(y, scores)
  precision, recall = hits / (hits + false_alarms), hits / max(y.sum(), 1)
  return float((np.diff(recall, prepend=0) * precision).sum())


def pick_threshold(y, scores, min_precision):
  """The threshold with the most recall among those with at least min_precision, or None if there isn't one."""
  hits, false_alarms, thresholds = _counts_per_threshold(y, scores)
  good = hits / (hits + false_alarms) >= min_precision
  return float(thresholds[good][-1]) if good.any() else None  # recall only grows as the threshold drops, so take the last


def cheapest_threshold(p, cost_false_alarm, cost_miss):
  """Raise an alarm when a miss would cost more than a false one. Needs calibrated p."""
  return p >= cost_false_alarm / (cost_false_alarm + cost_miss)


def log_loss(y, p):
  """The average surprise at the truth. One confident mistake costs more than many timid ones."""
  p = np.clip(p, 1e-15, 1 - 1e-15)
  return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def slice_scores(y, predicted, groups, score=accuracy):
  """The same score for each group of rows. A good average can hide a camera, or a country, where the model fails."""
  return {g: (score(y[groups == g], predicted[groups == g]), int((groups == g).sum())) for g in np.unique(groups).tolist()}


# --- calibration: does 0.8 happen 80% of the time? ---

def expected_calibration_error(y, p, bins=10):
  """The gap between the promised and the real rate, averaged over bins of p."""
  which = np.minimum((p * bins).astype(int), bins - 1)
  gaps = [abs(p[which == b].mean() - y[which == b].mean()) * (which == b).mean() for b in range(bins) if (which == b).any()]
  return float(sum(gaps))


class IsotonicCalibration:
  """Maps scores to probabilities with the best-fitting curve that never goes down. Fit it on held-out rows."""
  def fit(self, scores, y):
    self.x, group = np.unique(scores, return_inverse=True)
    count = np.bincount(group)
    rate = np.bincount(group, weights=y) / count
    # pool adjacent violators: whenever a step goes down, merge it with the one before into their average
    blocks = []  # [rate, rows, distinct scores covered]
    for r, n in zip(rate, count):
      blocks.append([r, n, 1])
      while len(blocks) > 1 and blocks[-2][0] >= blocks[-1][0]:
        r2, n2, k2 = blocks.pop()
        r1, n1, k1 = blocks.pop()
        blocks.append([(r1 * n1 + r2 * n2) / (n1 + n2), n1 + n2, k1 + k2])
    self.rate = np.repeat([b[0] for b in blocks], [b[2] for b in blocks])
    return self

  def predict(self, scores):
    return np.interp(scores, self.x, self.rate)


def undo_downsampling(p, kept):
  """Fixes p from a model trained on only a `kept` share of the negatives, which made positives look more common."""
  return kept * p / (kept * p + 1 - p)


# --- regression ---

def regression_scores(y, predicted):
  """MAE treats every unit of error the same, RMSE punishes big ones, and R2 is the share of the variance explained."""
  error = predicted - y
  spread = ((y - y.mean()) ** 2).sum()
  return {
      "mae": float(np.abs(error).mean()),
      "rmse": float(np.sqrt((error ** 2).mean())),
      "r2": float(1 - (error ** 2).sum() / max(spread, 1e-12)),
      "mape": float((np.abs(error) / np.maximum(np.abs(y), 1e-12)).mean()),
  }


# --- language models ---

def perplexity(token_log_probs):
  """e^(average loss): how many equally likely tokens the model is, in effect, choosing between."""
  return float(np.exp(-np.mean(token_log_probs)))
