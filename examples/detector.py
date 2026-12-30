import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stackgrad import AdamW, BatchNorm2d, Conv2d, Module, Tensor, cosine_lr, focal_loss, no_grad
from stackgrad.vision.boxes import iou, nms_per_class
from stackgrad.vision.detect import mean_average_precision

# A small object detector in the style of YOLOv10, on images it draws itself: squares and circles on noise.
# Every cell of an 8 x 8 grid says what object its center belongs to, and how far the box reaches to each side.
#
# Several cells see the same object. Classic YOLO lets them all predict it, which trains fast, and removes the duplicates
# with NMS afterwards. YOLOv10 trains a second head beside it where only one cell per object may answer, so it needs no NMS.

SIZE, STRIDE, CLASSES = 64, 8, ("square", "circle")
GRID = SIZE // STRIDE
CENTERS = (np.stack(np.meshgrid(np.arange(GRID), np.arange(GRID)), axis=-1).reshape(-1, 2) + 0.5) * STRIDE  # (cells, 2), as x, y


def draw_scene(rng):
  """An image (1, 64, 64), its boxes (N, 4), and their classes (N,)."""
  image = rng.normal(0, 0.15, (SIZE, SIZE))
  ys, xs = np.mgrid[:SIZE, :SIZE] + 0.5
  boxes, classes = [], []
  for _ in range(rng.integers(1, 4)):
    side = rng.integers(12, 28)
    x, y = rng.integers(0, SIZE - side, 2)
    box = np.array([x, y, x + side, y + side], float)
    if boxes and iou(box[None], np.array(boxes)).max() > 0.1:
      continue
    kind = rng.integers(2)
    if kind == 0:
      inside = (xs > x) & (xs < x + side) & (ys > y) & (ys < y + side)
    else:
      inside = (xs - x - side / 2) ** 2 + (ys - y - side / 2) ** 2 < (side / 2) ** 2
    image[inside] += rng.uniform(0.6, 1.2)
    boxes.append(box)
    classes.append(kind)
  return image[None].astype(np.float32), np.array(boxes), np.array(classes)


class Head(Module):
  def __init__(self, channels):
    super().__init__()
    self.conv, self.norm = Conv2d(channels, channels, 3, padding=1), BatchNorm2d(channels)
    self.out = Conv2d(channels, len(CLASSES) + 4, 1)
    self.out.bias.data[:len(CLASSES)] = -4.6  # start at "1% chance of an object", or the many empty cells swamp the first steps

  def forward(self, x):
    """Class logits (N, cells, classes) and distances from the cell's center to the box's sides (N, cells, 4), in pixels."""
    y = self.out(self.norm(self.conv(x)).relu())
    y = y.permute(0, 2, 3, 1).reshape(x.shape[0], -1, len(CLASSES) + 4)
    return y[..., :len(CLASSES)], y[..., len(CLASSES):].exp() * STRIDE


class Detector(Module):
  def __init__(self, widths=(16, 32, 64)):
    super().__init__()
    channels = (1, *widths)
    self.convs = [Conv2d(a, b, 3, stride=2, padding=1) for a, b in zip(channels, widths)]  # 64 -> 32 -> 16 -> 8 pixels
    self.norms = [BatchNorm2d(w) for w in widths]
    self.many, self.one = Head(widths[-1]), Head(widths[-1])

  def forward(self, x):
    for conv, norm in zip(self.convs, self.norms):
      x = norm(conv(x)).relu()
    # the one-answer head gives few cells a signal, so the features learn from the other head alone
    return self.many(x), self.one(x.detach())


def to_boxes(distances):
  left_top, right_bottom = distances[..., :2], distances[..., 2:]
  return np.concatenate([CENTERS - left_top, CENTERS + right_bottom], axis=-1)


def assign_cells(logits, distances, boxes, classes, per_object):
  """Which cells answer for which object: the per_object cells inside each box that already predict it best."""
  chosen = {}  # cell -> object
  overlap = iou(to_boxes(distances), boxes)                                       # (cells, objects)
  inside = ((CENTERS[:, None] > boxes[:, :2]) & (CENTERS[:, None] < boxes[:, 2:])).all(axis=-1)
  probability = 1 / (1 + np.exp(-logits[:, classes]))
  quality = np.where(inside, probability ** 0.5 * overlap ** 6 + 1e-9, 0.0)       # the box counts most
  for obj in range(len(boxes)):
    for cell in np.argsort(-quality[:, obj])[:per_object]:
      if quality[cell, obj] > 0 and (cell not in chosen or quality[cell, obj] > quality[cell, chosen[cell]]):
        chosen[cell] = obj
  return chosen


def detection_loss(output, scenes, per_object):
  logits, distances = output
  target = np.zeros(logits.shape, np.float32)
  images, cells, wanted = [], [], []
  for i, (_, boxes, classes) in enumerate(scenes):
    chosen = assign_cells(logits.numpy()[i], distances.numpy()[i], boxes, classes, per_object)
    for cell, obj in chosen.items():
      target[i, cell, classes[obj]] = 1
      images.append(i)
      cells.append(cell)
      wanted.append(np.concatenate([CENTERS[cell] - boxes[obj, :2], boxes[obj, 2:] - CENTERS[cell]]))
  n = max(len(cells), 1)
  class_loss = focal_loss(logits, target) / n

  # 1 - IoU, straight from the four distances: both boxes contain the cell's center
  ours, true = distances[np.array(images), np.array(cells)], Tensor(np.array(wanted, np.float32))
  shared = (ours + true - (ours - true).abs()) / 2                                # the smaller of each pair
  intersection = (shared[:, 0] + shared[:, 2]) * (shared[:, 1] + shared[:, 3])
  our_area = (ours[:, 0] + ours[:, 2]) * (ours[:, 1] + ours[:, 3])
  true_area = (true[:, 0] + true[:, 2]) * (true[:, 1] + true[:, 3])
  return class_loss + (1.0 - intersection / (our_area + true_area - intersection)).mean()


def detections(output, use_nms, min_score=0.05):
  """[(image, class, score, box)] for a batch."""
  logits, distances = output[0].numpy(), output[1].numpy()
  found = []
  for i in range(len(logits)):
    scores = 1 / (1 + np.exp(-logits[i]))
    cells, classes = np.nonzero(scores > min_score)
    boxes, scores = to_boxes(distances[i])[cells], scores[cells, classes]
    keep = nms_per_class(boxes, scores, classes, 0.6) if use_nms and len(boxes) else range(len(boxes))
    found += [(i, classes[j], scores[j], boxes[j]) for j in keep]
  return found


def evaluate(model, scenes):
  """mAP at IoU 0.5 of three ways to read the detector."""
  model.eval()
  with no_grad():
    many, one = model(Tensor(np.stack([s[0] for s in scenes])))
  model.train()
  truth = {c: {i: boxes[classes == c] for i, (_, boxes, classes) in enumerate(scenes)} for c in range(len(CLASSES))}
  results = {}
  for name, output, use_nms in [("many answers + NMS", many, True), ("many answers, no NMS", many, False), ("one answer, no NMS", one, False)]:
    predictions = {}
    for image, c, score, box in detections(output, use_nms):
      predictions.setdefault(c, []).append((image, score, box))
    results[name] = mean_average_precision(predictions, truth)
  return results


def train(steps, batch=16, lr=3e-3, seed=0, log=print):
  np.random.seed(seed)
  rng = np.random.default_rng(seed)
  model = Detector()
  opt = AdamW(model.parameters(), lr=lr)
  for step in range(1, steps + 1):
    opt.lr = cosine_lr(step, lr, lr / 100, 20, steps)
    scenes = [draw_scene(rng) for _ in range(batch)]
    many, one = model(Tensor(np.stack([s[0] for s in scenes])))
    loss = detection_loss(many, scenes, per_object=4) + detection_loss(one, scenes, per_object=1)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 100 == 0:
      log(f"step {step:4d}  loss {loss.item():.3f}")
  return model


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--steps", type=int, default=800)
  args = p.parse_args()
  start = time.time()
  model = train(args.steps)
  held_out = np.random.default_rng(12345)
  results = evaluate(model, [draw_scene(held_out) for _ in range(300)])
  print(f"trained in {time.time() - start:.0f} s. mAP@0.5 on 300 new images:")
  for name, score in results.items():
    print(f"  {name:22s} {score:.3f}")


if __name__ == "__main__":
  main()
