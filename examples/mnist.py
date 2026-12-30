import argparse
import gzip
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stackgrad import (
  LSTM,
  AdamW,
  Conv2d,
  DataLoader,
  Flatten,
  Linear,
  MaxPool2d,
  Module,
  ReLU,
  Sequential,
  Tensor,
  cosine_lr,
  cross_entropy_loss,
  no_grad,
)
from stackgrad.ml.metrics import accuracy
from stackgrad.vision import ResNet, ViT

# One dataset, five kinds of network. Run each and compare: uv run python examples/mnist.py --model cnn
# The files are the first two at https://ossci-datasets.s3.amazonaws.com/mnist/, saved to data/mnist.


def load_digits():
  """60,000 handwritten digits: images (N, 1, 28, 28) in 0..1, and labels (N,)."""
  with gzip.open(ROOT / "data/mnist/train-images-idx3-ubyte.gz") as f:
    images = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 1, 28, 28) / np.float32(255)
  with gzip.open(ROOT / "data/mnist/train-labels-idx1-ubyte.gz") as f:
    labels = np.frombuffer(f.read(), np.uint8, offset=8).astype(np.int64)
  return images, labels


class RowReader(Module):
  """An LSTM that reads the image as a sequence of 28 rows, top to bottom."""
  def __init__(self):
    super().__init__()
    self.lstm, self.head = LSTM(28, 64), Linear(64, 10)

  def forward(self, x):
    outputs, _ = self.lstm(x.reshape(-1, 28, 28))
    return self.head(outputs[:, -1])


MODELS = {
    "mlp": lambda: Sequential(Flatten(), Linear(784, 128), ReLU(), Linear(128, 10)),
    "cnn": lambda: Sequential(Conv2d(1, 8, 3, padding=1), ReLU(), MaxPool2d(2), Conv2d(8, 16, 3, padding=1), ReLU(), MaxPool2d(2),
                              Flatten(), Linear(16 * 7 * 7, 10)),
    "resnet": lambda: ResNet(1, 10, widths=(8, 16, 32), blocks_per_stage=1),
    "vit": lambda: ViT(28, 7, 1, 10, d_model=64, n_layers=2),
    "lstm": RowReader,
}


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--model", default="cnn", choices=MODELS)
  p.add_argument("--steps", type=int, default=600)
  p.add_argument("--batch", type=int, default=64)
  p.add_argument("--lr", type=float, default=3e-3)
  args = p.parse_args()

  np.random.seed(0)
  images, labels = load_digits()
  train_x, train_y, test_x, test_y = images[:50_000], labels[:50_000], images[50_000:], labels[50_000:]
  model = MODELS[args.model]()
  opt = AdamW(model.parameters(), lr=args.lr)
  print(f"{args.model}: {sum(p.data.size for p in model.parameters()):,} weights")

  start, step = time.time(), 0
  while step < args.steps:
    for x, y in DataLoader(train_x, train_y, args.batch):
      step += 1
      opt.lr = cosine_lr(step, args.lr, args.lr / 100, 20, args.steps)
      loss = cross_entropy_loss(model(Tensor(x)), y)
      opt.zero_grad()
      loss.backward()
      opt.step()
      if step % 100 == 0:
        print(f"step {step:4d}  loss {loss.item():.3f}", flush=True)
      if step == args.steps:
        break

  model.eval()
  with no_grad():
    predicted = np.concatenate([model(Tensor(x)).numpy().argmax(axis=1) for x in np.array_split(test_x, 40)])
  print(f"held-out accuracy {accuracy(test_y, predicted):.4f} after {time.time() - start:.0f} s")


if __name__ == "__main__":
  main()
