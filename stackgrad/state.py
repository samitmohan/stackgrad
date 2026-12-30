import json
import os
from pathlib import Path

import numpy as np

_DTYPES = {"F32": np.float32, "F16": np.float16, "F64": np.float64, "I64": np.int64, "I32": np.int32, "U8": np.uint8}


def load_safetensors(path):
  return dict(iter_safetensors(path))


def iter_safetensors(path):
  with open(path, "rb") as f:
    n = int.from_bytes(f.read(8), "little")
    header = json.loads(f.read(n))
  raw = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
  for name, info in header.items():
    if name == "__metadata__":
      continue
    start, end = info["data_offsets"]
    b = raw[start:end]
    if info["dtype"] == "BF16":
      # bf16 is the top half of an f32, so shifting its bits up 16 rebuilds the f32 exactly
      arr = (b.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
      arr = np.array(b.view(_DTYPES[info["dtype"]]))
    yield name, arr.reshape(info["shape"])


def save_training(path, model, optimizer, step):
  """Everything a run needs to continue as if it never stopped: weights, optimizer state, step, and the random state."""
  _, keys, position, has_gauss, gauss = np.random.get_state()
  state = {f"model.{k}": v for k, v in model.state_dict().items()}
  state.update({f"optimizer.{k}": v for k, v in optimizer.state_dict().items()})
  path = Path(path)
  tmp = path.with_name(path.name + ".tmp.npz")
  np.savez(tmp, step=step, rng_keys=keys, rng_rest=np.array([position, has_gauss, gauss]), **state)
  os.replace(tmp, path)  # a crash while writing leaves the old file whole


def load_training(path, model, optimizer):
  """Restores save_training's file in place and returns the step it was saved at."""
  with np.load(path) as data:
    state = {k: data[k] for k in data.files}
  for part, target in (("model.", model), ("optimizer.", optimizer)):
    target.load_state_dict({k[len(part):]: v for k, v in state.items() if k.startswith(part)})
  position, has_gauss, gauss = state["rng_rest"]
  np.random.set_state(("MT19937", state["rng_keys"], int(position), int(has_gauss), float(gauss)))
  return int(state["step"])
