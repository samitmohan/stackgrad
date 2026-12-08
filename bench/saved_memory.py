"""Memory a forward pass keeps alive, with and without the autograd graph.

The 22.7M-parameter TinyStories model from train_gpt.py, one batch of 8 x 256 tokens on the NumPy backend.
tracemalloc sees NumPy's allocations, so "held" is what stays allocated after the forward pass while the
output is still referenced: the logits plus, with grad on, every activation saved for backward.

  python bench/saved_memory.py    # writes bench/results/saved_memory.json
"""
import gc
import json
import platform
import sys
import tracemalloc
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stackgrad import TransformerLM
from stackgrad.tensor import no_grad

MB = 1024 * 1024


def held(model, ids, grad):
  gc.collect()
  tracemalloc.start()
  base = tracemalloc.get_traced_memory()[0]
  if grad:
    out = model(ids).realize()
  else:
    with no_grad():
      out = model(ids).realize()
  kept = tracemalloc.get_traced_memory()[0] - base
  logits = out.data.nbytes
  after_backward = None
  if grad:
    out.sum().backward()
    del out
    gc.collect()
    after_backward = tracemalloc.get_traced_memory()[0] - base
  tracemalloc.stop()
  return kept, logits, after_backward


def main():
  np.random.seed(0)
  model = TransformerLM(10_000, 256, 512, 4, 16, 1344)
  ids = np.random.randint(0, 10_000, (8, 256))
  params = sum(p.data.size for p in model.parameters())
  g_kept, logits, g_after = held(model, ids, grad=True)
  for p in model.parameters():
    p.grad = None
  n_kept, _, _ = held(model, ids, grad=False)
  result = {
    "model": "TransformerLM(vocab 10000, context 256, d_model 512, 4 layers, 16 heads, d_ff 1344)",
    "params": params,
    "batch": [8, 256],
    "backend": "numpy",
    "held_mb_with_grad": round(g_kept / MB, 1),
    "held_mb_no_grad": round(n_kept / MB, 1),
    "logits_mb": round(logits / MB, 1),
    "held_mb_after_backward": round(g_after / MB, 1),
    "ratio": round(g_kept / n_kept, 1),
    "numpy": np.__version__,
    "python": platform.python_version(),
    "machine": platform.machine(),
  }
  out = Path(__file__).resolve().parent / "results" / "saved_memory.json"
  out.write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  main()
