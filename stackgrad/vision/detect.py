import numpy as np

from .boxes import iou, to_center, to_corners

# What sits around a detector's network. Before the loss: anchors, matching, encoding. After the network: decoding, and
# average precision to score it. boxes.py has the NMS that runs in between.


def make_anchors(grid_h, grid_w, stride, sizes, ratios=(0.5, 1.0, 2.0)):
  """One box per (size, ratio) centered on every cell of a feature map: (grid_h * grid_w * len(sizes) * len(ratios), 4)."""
  shapes = [(size * np.sqrt(ratio), size / np.sqrt(ratio)) for size in sizes for ratio in ratios]  # same area, other shapes
  ys, xs = np.meshgrid(np.arange(grid_h), np.arange(grid_w), indexing="ij")
  centers = (np.stack([xs, ys], axis=-1).reshape(-1, 1, 2) + 0.5) * stride                 # (cells, 1, 2)
  centers = np.broadcast_to(centers, (len(centers), len(shapes), 2))
  sizes_wh = np.broadcast_to(np.array(shapes), centers.shape)
  return to_corners(np.concatenate([centers, sizes_wh], axis=-1).reshape(-1, 4))


def encode(boxes, anchors):
  """The move from each anchor to its box: shift as a fraction of the anchor's size, scale as a log ratio."""
  # fractions and logs put a 10-pixel and a 500-pixel box on the same scale, so one loss fits both
  box, anchor = to_center(boxes), to_center(anchors)
  shift = (box[:, :2] - anchor[:, :2]) / anchor[:, 2:]
  scale = np.log(np.maximum(box[:, 2:], 1e-9) / anchor[:, 2:])
  return np.concatenate([shift, scale], axis=1)


def decode(offsets, anchors):
  """The inverse of encode: what the network predicted -> boxes."""
  anchor = to_center(anchors)
  center = anchor[:, :2] + offsets[:, :2] * anchor[:, 2:]
  size = anchor[:, 2:] * np.exp(np.clip(offsets[:, 2:], None, 4.0))  # an untrained network can ask for e^50
  return to_corners(np.concatenate([center, size], axis=1))


def match_anchors(anchors, truth, positive=0.5, negative=0.4):
  """For each anchor, the index of the true box it should predict, -1 for background, or -2 to leave out of the loss."""
  if len(truth) == 0:
    return np.full(len(anchors), -1)
  overlap = iou(anchors, truth)                  # (anchors, truth)
  best = overlap.max(axis=1)
  match = np.where(best >= positive, overlap.argmax(axis=1), -2)
  match[best < negative] = -1
  # a true box no anchor overlaps well still needs someone to predict it: its closest anchor
  match[overlap.argmax(axis=0)] = np.arange(len(truth))
  return match


def roi_align(features, box, out_size, scale):
  """Resamples the part of a (C, H, W) feature map under `box` to (C, out_size, out_size), without rounding the box."""
  # RoI pool rounds to whole cells first; at stride 16 that moves a box by up to 8 pixels, too much for a mask
  _, H, W = features.shape
  x1, y1, x2, y2 = np.asarray(box) * scale - 0.5  # image pixels -> feature cells, whose centers sit at whole numbers
  steps = (np.arange(out_size) + 0.5) / out_size
  ys = np.clip(y1 + steps * (y2 - y1), 0, H - 1)
  xs = np.clip(x1 + steps * (x2 - x1), 0, W - 1)
  y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
  y_next, x_next = np.minimum(y0 + 1, H - 1), np.minimum(x0 + 1, W - 1)
  fy, fx = (ys - y0)[:, None], xs - x0
  top = features[:, y0][:, :, x0] * (1 - fx) + features[:, y0][:, :, x_next] * fx
  bottom = features[:, y_next][:, :, x0] * (1 - fx) + features[:, y_next][:, :, x_next] * fx
  return top * (1 - fy) + bottom * fy


def average_precision(predictions, truth, threshold=0.5):
  """Area under the precision-recall curve for one class.

  predictions: (image id, score, box) for every detection. truth: {image id: (N, 4) boxes}.
  """
  n_truth = sum(len(boxes) for boxes in truth.values())
  if n_truth == 0 or not predictions:
    return 0.0
  found = {image: np.zeros(len(boxes), bool) for image, boxes in truth.items()}
  correct = []
  # best score first, as if lowering the confidence threshold one detection at a time
  for image, _, box in sorted(predictions, key=lambda p: -p[1]):
    boxes = truth.get(image, np.zeros((0, 4)))
    overlap = iou(np.asarray(box)[None], boxes)[0] if len(boxes) else np.zeros(1)
    best = overlap.argmax()
    # a second detection of an object already found is a mistake, not another hit
    hit = overlap[best] >= threshold and not found[image][best]
    if hit:
      found[image][best] = True
    correct.append(hit)

  hits = np.cumsum(correct)
  recall = hits / n_truth
  precision = hits / np.arange(1, len(hits) + 1)
  # precision at a recall is the best one reachable at that recall or beyond, which removes the zigzag
  precision = np.maximum.accumulate(precision[::-1])[::-1]
  return float(np.sum(np.diff(recall, prepend=0.0) * precision))


def mean_average_precision(predictions, truth, thresholds=(0.5,)):
  """AP averaged over classes and IoU thresholds; COCO's mAP uses np.arange(0.5, 1.0, 0.05). Both inputs map class -> average_precision's."""
  scores = [average_precision(predictions.get(c, []), truth[c], t) for c in truth for t in thresholds]
  return float(np.mean(scores))


def mean_iou(predicted, truth, n_classes):
  """Segmentation's score: IoU of the predicted and true pixels of each class, averaged over the classes present."""
  scores = []
  for c in range(n_classes):
    p, t = predicted == c, truth == c
    if (p | t).any():
      scores.append((p & t).sum() / (p | t).sum())
  return float(np.mean(scores))
