import itertools
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as TF

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stackgrad import AdamW, Tensor, cross_entropy_loss
from stackgrad.vision import boxes as B
from stackgrad.vision import detect as D
from stackgrad.vision import image as I
from stackgrad.vision.models import VAE, ResNet, UNet, ViT
from stackgrad.vision.tracker import ByteTracker, KalmanBox, assign, tracking_scores

rng = np.random.default_rng(0)


def random_boxes(n, size=100):
  corner = rng.uniform(0, size, (n, 2))
  return np.concatenate([corner, corner + rng.uniform(5, 40, (n, 2))], axis=1)


def test_image_ops():
  img = rng.random((7, 9, 3))
  t = torch.tensor(img).permute(2, 0, 1)[None]
  for h, w, corners in [(14, 18, True), (14, 18, False), (4, 5, False), (3, 20, True)]:
    want = TF.interpolate(t, (h, w), mode="bilinear", align_corners=corners)[0].permute(1, 2, 0).numpy()
    assert np.allclose(I.resize(img, h, w, corners), want)
  assert np.allclose(I.gaussian_blur(np.full((6, 6), 3.0)), 3.0)  # weights sum to 1
  ramp = np.tile(np.arange(8.0), (8, 1))
  assert np.allclose(I.sobel(ramp)[1:-1, 1:-1], 8.0)              # slope 1 across: 1 + 2 + 1 taps, two pixels apart
  dark = rng.integers(0, 50, (32, 32)).astype(np.uint8)
  assert I.equalize(dark).min() == 0 and I.equalize(dark).max() == 255
  assert (I.equalize(np.full((3, 3), 7, np.uint8)) == 7).all()

  square, scale, left, top = I.letterbox(np.zeros((50, 100)), 64)
  box = np.array([[10.0, 5.0, 60.0, 45.0]])
  assert square.shape == (64, 64) and np.allclose(I.unletterbox(box * scale + [left, top, left, top], scale, left, top), box)


def test_augmentation_moves_boxes():
  img = np.zeros((20, 30))
  img[4:9, 6:16] = 1
  box = np.array([[6.0, 4.0, 16.0, 9.0]])

  def lit(image):
    ys, xs = np.nonzero(image)
    return [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
  flipped, moved = I.flip(img, box)
  assert np.allclose(moved[0], lit(flipped))
  cut, moved, kept = I.crop(img, box, 2, 8, 10, 15)
  assert np.allclose(moved[0], lit(cut)) and kept.tolist() == [0]
  assert len(I.crop(img, box, 10, 20, 5, 5)[1]) == 0
  grid, moved = I.mosaic([np.zeros((20, 30))] * 3 + [img], [np.zeros((0, 4))] * 3 + [box])
  assert np.allclose(moved[0], lit(grid))

  images, labels = rng.random((6, 1, 8, 8)), np.eye(3)[[0, 1, 2, 0, 1, 2]]
  for mixed, soft in [I.mixup(images, labels, rng), I.cutmix(images, labels, rng)]:
    assert mixed.shape == images.shape and np.allclose(soft.sum(axis=1), 1)


def test_box_overlaps():
  a, b = random_boxes(6), random_boxes(5)
  assert np.allclose(B.to_corners(B.to_center(a)), a)
  # the slow way: count points of a fine grid that fall inside each box
  grid = np.stack(np.meshgrid(np.arange(0, 145, 0.25), np.arange(0, 145, 0.25)), axis=-1).reshape(-1, 2) + 0.125

  def inside(box):
    return ((grid >= box[:2]) & (grid < box[2:])).all(axis=1)
  slow = np.array([[(inside(p) & inside(q)).sum() / (inside(p) | inside(q)).sum() for q in b] for p in a])
  assert np.abs(B.iou(a, b) - slow).max() < 0.01
  same = np.diag(B.giou(a, a)), np.diag(B.ciou(a, a)), np.diag(B.iou(a, a))
  assert all(np.allclose(s, 1) for s in same)
  near, far, me = np.array([[20.0, 0, 30, 10]]), np.array([[90.0, 0, 100, 10]]), np.array([[0.0, 0, 10, 10]])
  assert B.iou(me, near) == B.iou(me, far) == 0
  assert B.giou(me, near) > B.giou(me, far) and B.ciou(me, near) > B.ciou(me, far)
  assert np.isclose(B.giou(me, near)[0, 0], -1 / 3)  # the box around both is 30 wide and 20 of it is filled


def test_nms():
  boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60], [0, 0, 10, 9]], float)
  scores, classes = np.array([0.8, 0.9, 0.7, 0.6]), np.array([0, 0, 0, 1])
  assert B.nms(boxes, scores).tolist() == [1, 2]
  assert B.nms_per_class(boxes, scores, classes).tolist() == [1, 2, 3]  # the other class survives
  keep, soft = B.soft_nms(boxes, scores)
  assert keep[0] == 1 and len(keep) == 4 and soft[keep.tolist().index(0)] < 0.8 and soft[keep.tolist().index(2)] == 0.7
  assert len(B.nms(np.zeros((0, 4)), np.zeros(0))) == 0


def test_anchors_and_matching():
  anchors = D.make_anchors(4, 5, stride=16, sizes=(16, 32))
  assert anchors.shape == (4 * 5 * 6, 4) and np.allclose(B.area(anchors)[:3], 256)
  truth = random_boxes(3, 50)
  assert np.allclose(D.decode(D.encode(truth, anchors[:3]), anchors[:3]), truth)
  match = D.match_anchors(anchors, truth)
  overlap = B.iou(anchors, truth)
  assert set(match[match >= 0]) == {0, 1, 2}  # every object has an anchor
  assert (overlap[match == -1].max(axis=1) < 0.4).all()
  assert (D.match_anchors(anchors, np.zeros((0, 4))) == -1).all()


def test_roi_align():
  # on a feature map that is a tilted plane, bilinear sampling is exact, so the answer is the plane at the sample points
  ys, xs = np.mgrid[0:16, 0:16]
  plane = (2.0 * xs + 3.0 * ys)[None]
  out = D.roi_align(plane, (32, 48, 96, 112), 4, scale=1 / 8)
  steps = (np.arange(4) + 0.5) / 4
  want = 2 * (4 - 0.5 + steps * 8) + 3 * (6 - 0.5 + steps * 8)[:, None]
  assert np.allclose(out[0], want)


def test_average_precision():
  box = np.array([0.0, 0, 10, 10])
  truth = {0: np.array([box, box + 50]), 1: np.array([box])}
  perfect = [(0, 0.9, box), (0, 0.8, box + 50), (1, 0.7, box)]
  assert D.average_precision(perfect, truth) == 1.0
  # hit, miss (a duplicate), hit, and one never found: precision 1 up to recall 1/3, then 2/3 up to recall 2/3
  mixed = [(0, 0.9, box), (0, 0.8, box), (1, 0.7, box)]
  assert np.isclose(D.average_precision(mixed, truth), 1 / 3 + 2 / 3 * 1 / 3)
  assert D.average_precision([(0, 0.9, box + 3)], {0: box[None]}, 0.5) == 0.0  # IoU 49 / 151
  assert np.isclose(D.mean_average_precision({0: perfect}, {0: truth, 1: {0: box[None]}}), 0.5)
  assert np.isclose(D.mean_iou(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 3), (1 / 2 + 2 / 3) / 2)


def test_assignment():
  for n, m in itertools.product(range(1, 6), range(1, 7)):
    for _ in range(5):
      cost = rng.normal(size=(n, m)) if rng.random() < 0.7 else rng.integers(0, 3, (n, m))  # small ints force ties
      rows, cols = assign(cost)
      small, big = sorted((n, m))
      table = cost if n <= m else cost.T
      best = min(sum(table[i, c] for i, c in enumerate(p)) for p in itertools.permutations(range(big), small))
      assert len(set(cols)) == len(rows) == small and np.isclose(cost[rows, cols].sum(), best)


def test_kalman():
  # a box moving 3 pixels a frame, seen with noise: the filter learns the speed and beats the raw detections
  true = np.array([[10 + 3 * t, 20.0, 40 + 3 * t, 80.0] for t in range(60)])
  seen = true + rng.normal(0, 2, true.shape)
  kf, filtered = KalmanBox(seen[0]), []
  for box in seen[1:]:
    kf.predict()
    kf.update(box)
    filtered.append(kf.box())
  assert abs(kf.x[4] - 3) < 0.3
  assert np.abs(np.array(filtered)[20:] - true[21:]).mean() < np.abs(seen[21:] - true[21:]).mean()


def crossing_video():
  """Two people cross. The far one is half hidden, and so detected weakly, for 8 frames."""
  truth, frames = [], []
  for t in range(60):
    boxes = np.array([[5.0 * t, 50, 5.0 * t + 30, 120], [300 - 5.0 * t, 60, 330 - 5.0 * t, 130]])
    truth.append([(0, boxes[0]), (1, boxes[1])])
    scores = np.array([0.9, 0.25 if 20 <= t < 28 else 0.9])
    frames.append((boxes + rng.normal(0, 1, boxes.shape), scores))
  return truth, frames


def test_bytetrack():
  truth, frames = crossing_video()
  scores = {}
  for name, use_weak in [("sort", False), ("bytetrack", True)]:
    tracker = ByteTracker(use_weak=use_weak)
    scores[name] = tracking_scores(truth, [tracker.update(b, s) for b, s in frames])
    print(f"       {name:9s} mota {scores[name]['mota']:.3f}  idf1 {scores[name]['idf1']:.3f}  switches {scores[name]['switches']}")
  assert scores["bytetrack"]["mota"] > scores["sort"]["mota"]
  perfect = tracking_scores(truth, truth)
  assert perfect == {"mota": 1.0, "idf1": 1.0, "switches": 0}
  # one object whose track id changes halfway: 1 switch in 60 boxes, and the best single id covers half the video
  one = [[f[0]] for f in truth]
  swapped = [[(7 if t < 30 else 8, f[0][1])] for t, f in enumerate(one)]
  got = tracking_scores(one, swapped)
  assert got["switches"] == 1 and np.isclose(got["mota"], 1 - 1 / 60) and np.isclose(got["idf1"], 0.5)


# every model should be able to memorize one small batch
def memorize(model, loss_fn, steps):
  opt = AdamW(model.parameters(), lr=3e-3)
  first = None
  for _ in range(steps):
    loss = loss_fn()
    first = first or loss.item()
    opt.zero_grad()
    loss.backward()
    opt.step()
  assert loss.item() < 0.2 * first, f"{type(model).__name__}: {first:.3f} -> {loss.item():.3f}"
  assert all(p.grad is not None for p in model.parameters()), "a weight got no gradient"


def test_models_train():
  np.random.seed(0)
  x, y = Tensor(np.random.randn(8, 1, 16, 16)), np.arange(8) % 4
  for model in [ResNet(1, 4, widths=(8, 16)), ViT(16, 4, 1, 4, d_model=32, n_layers=2)]:
    memorize(model, lambda m=model: cross_entropy_loss(m(x), y), 40)
  masks = (np.random.rand(8, 16, 16) > 0.5).astype(int)
  masks[:] = x.numpy()[:, 0] > 0
  unet = UNet(1, 2, widths=(8, 16))
  memorize(unet, lambda: cross_entropy_loss(unet(x).permute(0, 2, 3, 1), masks), 40)


def test_vae():
  mean, log_var = Tensor(rng.normal(size=(5, 3))), Tensor(rng.normal(size=(5, 3)))
  p = torch.distributions.Normal(torch.tensor(mean.numpy()), torch.tensor(log_var.numpy()).mul(0.5).exp())
  want = torch.distributions.kl_divergence(p, torch.distributions.Normal(0.0, 1.0)).sum(-1).mean().item()
  assert np.isclose(VAE.kl_loss(mean, log_var).item(), want)


if __name__ == "__main__":
  for name, test in list(globals().items()):
    if name.startswith("test_"):
      test()
      print(f"[ok]   {name[5:].replace('_', ' ')}")
