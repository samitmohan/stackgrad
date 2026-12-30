import numpy as np

# Image operations on plain NumPy arrays: (H, W) or (H, W, C), row first. These run before a model sees the image.


def grayscale(image):
  """One brightness per pixel. Green counts most because the eye is most sensitive to it."""
  return image @ np.array([0.299, 0.587, 0.114])


def normalize(image, mean, std):
  """Per-channel (x - mean) / std on a 0-255 image, so every input arrives on the scale the model trained on."""
  return (image / 255.0 - np.asarray(mean)) / np.asarray(std)


def resize(image, out_h, out_w, align_corners=False):
  """Bilinear resize: each output pixel blends its four nearest input pixels, the closer ones more."""
  H, W = image.shape[:2]

  def source(n_out, n_in):
    if align_corners:  # the corner pixels' centers land on each other
      at = np.linspace(0, n_in - 1, n_out)
    else:              # the image edges land on each other, and a pixel's center sits half a pixel in
      at = (np.arange(n_out) + 0.5) * n_in / n_out - 0.5
    at = np.clip(at, 0, n_in - 1)
    low = np.floor(at).astype(int)
    return low, np.minimum(low + 1, n_in - 1), at - low

  y0, y1, fy = source(out_h, H)
  x0, x1, fx = source(out_w, W)
  extra = (1,) * (image.ndim - 2)  # so the weights broadcast over channels, if there are any
  fy, fx = fy.reshape(-1, 1, *extra), fx.reshape(1, -1, *extra)
  top = image[y0][:, x0] * (1 - fx) + image[y0][:, x1] * fx
  bottom = image[y1][:, x0] * (1 - fx) + image[y1][:, x1] * fx
  return top * (1 - fy) + bottom * fy


def filter2d(image, kernel):
  """Slides `kernel` over a grayscale image, repeating the border pixels so the size stays the same."""
  kh, kw = kernel.shape
  padded = np.pad(image, ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode="edge")
  windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))  # (H, W, kh, kw)
  return (windows * kernel).sum(axis=(-1, -2))


def gaussian_kernel(size, sigma):
  """Weights that fall off with distance from the center and sum to 1."""
  at = np.arange(size) - size // 2
  bell = np.exp(-(at ** 2) / (2 * sigma ** 2))
  kernel = np.outer(bell, bell)
  return kernel / kernel.sum()


def gaussian_blur(image, size=5, sigma=1.0):
  return filter2d(image, gaussian_kernel(size, sigma))


def sobel(image):
  """Edge strength: how fast brightness changes across and down, combined."""
  across = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
  return np.hypot(filter2d(image, across), filter2d(image, across.T))


def equalize(image):
  """Histogram equalization of a uint8 image: spread its brightnesses out so each range holds about as many pixels."""
  counts = np.bincount(image.reshape(-1), minlength=256)
  below = counts.cumsum()
  darkest = below[counts > 0][0]
  if darkest == image.size:  # a single brightness has nothing to spread
    return image
  table = np.clip(np.round((below - darkest) / (image.size - darkest) * 255), 0, 255)
  return table.astype(np.uint8)[image]


def letterbox(image, size, fill=114):
  """Fit an image into a size x size square without stretching it. Returns (square, scale, left, top)."""
  H, W = image.shape[:2]
  scale = size / max(H, W)
  h, w = round(H * scale), round(W * scale)
  top, left = (size - h) // 2, (size - w) // 2
  square = np.full((size, size, *image.shape[2:]), fill, dtype=np.float64)
  square[top:top + h, left:left + w] = resize(image, h, w)
  return square, scale, left, top


def unletterbox(boxes, scale, left, top):
  """Boxes found in the letterboxed square -> boxes in the original image."""
  return (boxes - np.array([left, top, left, top])) / scale


# --- augmentation: new training images that keep their label. A box has to move with its pixels. ---

def flip(image, boxes):
  """Mirror left to right."""
  W = image.shape[1]
  x1, y1, x2, y2 = boxes.T
  return image[:, ::-1], np.stack([W - x2, y1, W - x1, y2], axis=1)


def crop(image, boxes, top, left, h, w, min_visible=0.3):
  """Cut out a window. A box survives if at least min_visible of its area does. Returns (image, boxes, kept indices)."""
  shifted = boxes - np.array([left, top, left, top])
  clipped = np.clip(shifted, 0, [w, h, w, h])
  area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
  visible = np.prod(clipped[:, 2:] - clipped[:, :2], axis=1) / np.maximum(area, 1e-9)
  kept = np.flatnonzero(visible >= min_visible)
  return image[top:top + h, left:left + w], clipped[kept], kept


def mixup(images, one_hot, rng, alpha=0.2):
  """Blend each image, and its label, with another one from the batch."""
  keep = rng.beta(alpha, alpha)
  other = rng.permutation(len(images))
  return keep * images + (1 - keep) * images[other], keep * one_hot + (1 - keep) * one_hot[other]


def cutmix(images, one_hot, rng):
  """Paste a rectangle from another (N, C, H, W) image. The label splits by the area each image covers."""
  H, W = images.shape[-2:]
  h, w = int(H * rng.uniform(0.2, 0.6)), int(W * rng.uniform(0.2, 0.6))
  top, left = rng.integers(0, H - h + 1), rng.integers(0, W - w + 1)
  other = rng.permutation(len(images))
  mixed = images.copy()
  mixed[..., top:top + h, left:left + w] = images[other][..., top:top + h, left:left + w]
  keep = 1 - h * w / (H * W)
  return mixed, keep * one_hot + (1 - keep) * one_hot[other]


def mosaic(images, boxes):
  """Four same-sized images in a 2 x 2 grid (YOLO): small objects, and more of them, in one training image."""
  h, w = images[0].shape[:2]
  grid = np.concatenate([np.concatenate(images[:2], axis=1), np.concatenate(images[2:], axis=1)], axis=0)
  shifts = [(0, 0), (w, 0), (0, h), (w, h)]
  return grid, np.concatenate([b + np.array([dx, dy, dx, dy]) for b, (dx, dy) in zip(boxes, shifts)])
