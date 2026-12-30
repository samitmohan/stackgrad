import numpy as np

# After a model ships. The code stays the same but the world moves, and nothing crashes when it does.


def psi(reference, live, bins=10):
  """Population stability index between training and live values. Rule of thumb: under 0.1 is fine, over 0.25 has moved."""
  inner_edges = np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1])  # a tenth of the training rows in each bin

  def shares(x):
    counts = np.bincount(np.searchsorted(inner_edges, x), minlength=bins)
    return np.maximum(counts / len(x), 1e-4)  # an empty bin would divide by zero
  expected, actual = shares(reference), shares(live)
  return float(((actual - expected) * np.log(actual / expected)).sum())


def ks_statistic(a, b):
  """The largest gap between two cumulative distributions: 0 for the same one, 1 for no overlap."""
  points = np.concatenate([a, b])
  below_a = np.searchsorted(np.sort(a), points, side="right") / len(a)
  below_b = np.searchsorted(np.sort(b), points, side="right") / len(b)
  return float(np.abs(below_a - below_b).max())


def validate(row, schema):
  """The problems with one incoming row, as text. schema maps a name to (type, lowest, highest)."""
  problems = []
  for name, (kind, low, high) in schema.items():
    value = row.get(name)
    if value is None:
      problems.append(f"{name}: missing")
    elif isinstance(value, bool) or not isinstance(value, kind):  # Python counts True as an int
      problems.append(f"{name}: expected {kind.__name__}, got {type(value).__name__}")
    elif not low <= value <= high:  # also catches NaN, which is never between two numbers
      problems.append(f"{name}: {value} is outside [{low}, {high}]")
  problems += [f"{name}: unknown field" for name in row if name not in schema]
  return problems


def serving_skew(offline, online, tolerance=1e-6):
  """The share of rows, per feature, where the training pipeline and the live one disagree about the same event."""
  return {name: float((~np.isclose(offline[name], online[name], atol=tolerance, equal_nan=True)).mean()) for name in offline}


class Shadow:
  """Answers with the current model and runs the new one beside it on real traffic, so users never see a bad candidate."""
  def __init__(self, current, candidate):
    self.current, self.candidate = current, candidate
    self.requests = self.disagreements = self.errors = 0

  def predict(self, x):
    answer = self.current(x)
    self.requests += 1
    try:
      self.disagreements += bool(self.candidate(x) != answer)
    except Exception:  # noqa: BLE001 - whatever the candidate does, the user still gets an answer
      self.errors += 1
    return answer


def should_retrain(reference, live, live_score=None, baseline_score=None, max_psi=0.25, max_drop=0.05):
  """Returns the reasons to retrain. Inputs can be checked at once; the score has to wait for labels to arrive."""
  reasons = [f"{name} drifted" for name in reference if psi(reference[name], live[name]) > max_psi]
  if live_score is not None and baseline_score - live_score > max_drop:
    reasons.append(f"score fell from {baseline_score:.3f} to {live_score:.3f}")
  return reasons
