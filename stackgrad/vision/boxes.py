import numpy as np

# A box is (x1, y1, x2, y2): its top-left and bottom-right corners, x to the right and y down. Arrays of boxes are (N, 4).


def to_center(boxes):
  """(x1, y1, x2, y2) -> (center x, center y, width, height)."""
  x1, y1, x2, y2 = boxes.T
  return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1)


def to_corners(boxes):
  """(center x, center y, width, height) -> (x1, y1, x2, y2)."""
  cx, cy, w, h = boxes.T
  return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)


def area(boxes):
  return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])


def _overlap(a, b):
  """Intersection and union of every box in a with every box in b, both (len(a), len(b))."""
  a_grid = a[:, None]  # (A, 1, 4) broadcasts against b's (B, 4)
  top_left = np.maximum(a_grid[..., :2], b[..., :2])
  bottom_right = np.minimum(a_grid[..., 2:], b[..., 2:])
  size = np.clip(bottom_right - top_left, 0, None)  # boxes that miss each other would give a negative size
  intersection = size[..., 0] * size[..., 1]
  return intersection, area(a)[:, None] + area(b) - intersection


def iou(a, b):
  """Intersection over union of every pair: 1 for the same box, 0 for boxes that don't touch."""
  intersection, union = _overlap(a, b)
  return intersection / np.maximum(union, 1e-9)


def giou(a, b):
  """IoU minus the empty share of the smallest box around both, so boxes that don't touch still say how far apart they are."""
  intersection, union = _overlap(a, b)
  a_grid = a[:, None]
  size = np.maximum(a_grid[..., 2:], b[..., 2:]) - np.minimum(a_grid[..., :2], b[..., :2])
  around = np.maximum(size[..., 0] * size[..., 1], 1e-9)
  return intersection / np.maximum(union, 1e-9) - (around - union) / around


def ciou(a, b):
  """IoU minus a penalty for how far apart the centers are, and one for a different aspect ratio."""
  a_grid = a[:, None]
  size = np.maximum(a_grid[..., 2:], b[..., 2:]) - np.minimum(a_grid[..., :2], b[..., :2])
  diagonal = (size ** 2).sum(axis=-1)
  gap = (((a_grid[..., :2] + a_grid[..., 2:]) - (b[..., :2] + b[..., 2:])) ** 2).sum(axis=-1) / 4

  def angle(boxes):
    return np.arctan((boxes[:, 2] - boxes[:, 0]) / np.maximum(boxes[:, 3] - boxes[:, 1], 1e-9))
  shape = 4 / np.pi ** 2 * (angle(a)[:, None] - angle(b)) ** 2
  overlap = iou(a, b)
  return overlap - gap / np.maximum(diagonal, 1e-9) - shape ** 2 / np.maximum(1 - overlap + shape, 1e-9)


def nms(boxes, scores, threshold=0.5):
  """Non-maximum suppression: keep the best box, drop the ones that overlap it, repeat. Returns indices, best first."""
  order = np.argsort(-scores)
  keep = []
  while len(order):
    best, rest = order[0], order[1:]
    keep.append(best)
    order = rest[iou(boxes[[best]], boxes[rest])[0] <= threshold]
  return np.array(keep, dtype=int)


def nms_per_class(boxes, scores, classes, threshold=0.5):
  """NMS where only boxes of the same class compete: a person may overlap a bicycle."""
  # move each class to its own far-away area, so boxes of different classes can never overlap
  span = boxes.max() - boxes.min() + 1 if len(boxes) else 0
  return nms(boxes + classes[:, None] * span, scores, threshold)


def soft_nms(boxes, scores, sigma=0.5, min_score=0.001):
  """Lowers the score of an overlapping box instead of dropping it, which keeps real neighbors in a crowd."""
  scores = scores.astype(float)  # a copy
  left = np.arange(len(boxes))
  keep = []
  while len(left):
    best = left[scores[left].argmax()]
    keep.append(best)
    left = left[left != best]
    scores[left] *= np.exp(-iou(boxes[[best]], boxes[left])[0] ** 2 / sigma)
    left = left[scores[left] > min_score]
  return np.array(keep, dtype=int), scores[keep]
