import numpy as np


def latency_report(requests):
  """What users feel, from finished requests: seconds at the median (p50) and for the unlucky (p95), and total throughput."""
  first = [r.times[0] - r.arrived for r in requests]                                   # TTFT: queueing plus prefill
  gaps = np.concatenate([np.diff(r.times) for r in requests])                          # ITL: every pause between tokens
  per_token = [(r.times[-1] - r.times[0]) / (len(r.times) - 1) for r in requests if len(r.times) > 1]  # TPOT: one average each
  total = [r.times[-1] - r.arrived for r in requests]
  wall = max(r.times[-1] for r in requests) - min(r.arrived for r in requests)

  def spread(values):
    return {"p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95))} if len(values) else None
  return {
      "ttft": spread(first),
      "itl": spread(gaps),
      "tpot": spread(per_token),
      "total": spread(total),
      "tokens_per_second": sum(len(r.times) for r in requests) / wall,
  }


def goodput(requests, max_ttft, max_tpot):
  """The share of requests fast enough on both counts. Throughput alone rises with batch size while every user waits longer."""
  def fast(r):
    tpot = (r.times[-1] - r.times[0]) / max(len(r.times) - 1, 1)
    return r.times[0] - r.arrived <= max_ttft and tpot <= max_tpot
  return float(np.mean([fast(r) for r in requests]))
