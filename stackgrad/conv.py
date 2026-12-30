import numpy as np

from .layers import normal
from .module import Module
from .tensor import Tensor

# A convolution slides a small window over the image and takes one dot product per stop. im2col copies every window into a
# row of a matrix, so all those dot products become a single matmul. A transposed convolution runs the same steps backward.


def _pair(size):
  return size if isinstance(size, tuple) else (size, size)


def conv_output_size(size, kernel, stride=1, padding=0, dilation=1):
  """How many stops a window makes along one side of an image."""
  window = dilation * (kernel - 1) + 1  # dilation leaves gaps between the kernel's taps, so the window covers more
  return (size + 2 * padding - window) // stride + 1


def receptive_field(layers):
  """How many input pixels one output pixel sees, after a stack of (kernel, stride) layers."""
  field, step = 1, 1  # step: how far apart in the input two neighboring outputs are
  for kernel, stride in layers:
    field += (kernel - 1) * step
    step *= stride
  return field


class Conv2d(Module):
  """2D convolution over `(N, C, H, W)` input. `groups=in_channels` is a depthwise convolution."""
  def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1):
    super().__init__()
    assert in_channels > 0 and out_channels > 0, "channels must be positive"
    assert in_channels % groups == 0 and out_channels % groups == 0, "channels must split evenly into groups"
    self.in_channels, self.out_channels = in_channels, out_channels
    self.kernel_size = _pair(kernel_size)
    self.stride, self.padding, self.dilation, self.groups = stride, padding, dilation, groups

    kh, kw = self.kernel_size
    assert kh > 0 and kw > 0, "kernel_size must be positive"
    fan_in = in_channels // groups * kh * kw  # inputs each output pixel sums over
    self.weight = Tensor(normal((out_channels, fan_in), np.sqrt(2.0 / fan_in)), requires_grad=True)
    self.bias = Tensor(np.zeros(out_channels, dtype=np.float32), requires_grad=True)

  def forward(self, x):
    assert x.ndim == 4, f"Conv2d expects 4D input (N,C,H,W), got {x.ndim}D"
    N, _, H, W = x.shape
    kh, kw = self.kernel_size
    OH = conv_output_size(H, kh, self.stride, self.padding, self.dilation)
    OW = conv_output_size(W, kw, self.stride, self.padding, self.dilation)

    windows = x.im2col(kh, kw, self.stride, self.padding, self.dilation)  # (N*OH*OW, C*kh*kw), one row per output pixel
    if self.groups == 1:
      out = windows @ self.weight.T                                       # (N*OH*OW, out_channels)
    else:
      # each group of input channels meets only its own weights: G small matmuls instead of one big one
      G, fan_in = self.groups, self.weight.shape[1]
      windows = windows.reshape(-1, G, fan_in).transpose(0, 1)            # (G, N*OH*OW, fan_in)
      weight = self.weight.reshape(G, -1, fan_in).transpose(1, 2)         # (G, fan_in, out_channels / G)
      out = (windows @ weight).transpose(0, 1).reshape(-1, self.out_channels)
    out = out + self.bias
    return out.reshape(N, OH, OW, self.out_channels).permute(0, 3, 1, 2)


class ConvTranspose2d(Module):
  """Upsampling convolution: each input pixel paints a weighted kernel onto the output, and overlaps add up."""
  def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
    super().__init__()
    self.out_channels, self.kernel_size = out_channels, _pair(kernel_size)
    self.stride, self.padding = stride, padding
    kh, kw = self.kernel_size
    self.weight = Tensor(normal((in_channels, out_channels * kh * kw), np.sqrt(2.0 / (in_channels * kh * kw))), requires_grad=True)
    self.bias = Tensor(np.zeros(out_channels, dtype=np.float32), requires_grad=True)

  def forward(self, x):
    N, C, H, W = x.shape
    kh, kw = self.kernel_size
    # the inverse of conv_output_size
    OH = (H - 1) * self.stride - 2 * self.padding + kh
    OW = (W - 1) * self.stride - 2 * self.padding + kw
    pixels = x.permute(0, 2, 3, 1).reshape(-1, C)  # one row per input pixel
    patches = pixels @ self.weight                 # the patch each pixel paints: (N*H*W, out_channels*kh*kw)
    out = patches.col2im((N, self.out_channels, OH, OW), kh, kw, self.stride, self.padding)
    return out + self.bias.reshape(1, -1, 1, 1)


class _Pool2d(Module):
  """Cuts each channel into windows; a subclass says how to reduce a window to one number."""
  def __init__(self, kernel_size, stride=None, padding=0):
    super().__init__()
    self.kernel_size = _pair(kernel_size)
    self.stride = stride if stride is not None else self.kernel_size[0]
    self.padding = padding

  def reduce(self, windows):
    raise NotImplementedError

  def forward(self, x):
    assert x.ndim == 4, f"{type(self).__name__} expects 4D input (N,C,H,W), got {x.ndim}D"
    N, C, H, W = x.shape
    kh, kw = self.kernel_size
    OH = conv_output_size(H, kh, self.stride, self.padding)
    OW = conv_output_size(W, kw, self.stride, self.padding)

    windows = x.im2col(kh, kw, self.stride, self.padding)  # (N*OH*OW, C*kh*kw)
    out = self.reduce(windows.reshape(N, OH, OW, C, kh * kw))
    return out.permute(0, 3, 1, 2)


class MaxPool2d(_Pool2d):
  """Keep the largest value of each window, so only that pixel gets a gradient."""
  def __init__(self, kernel_size, stride=None):
    super().__init__(kernel_size, stride)  # no padding: a zero border could win over negative pixels

  def reduce(self, windows):
    return windows.max(axis=-1)


class AvgPool2d(_Pool2d):
  """Average each window."""
  def reduce(self, windows):
    return windows.mean(axis=-1)


class Upsample(Module):
  """Repeat every pixel `scale` times in both directions (nearest neighbor)."""
  def __init__(self, scale=2):
    super().__init__()
    self.scale = scale

  def forward(self, x):
    rows = np.arange(x.shape[2]).repeat(self.scale)
    cols = np.arange(x.shape[3]).repeat(self.scale)
    return x[:, :, rows][:, :, :, cols]


class Flatten(Module):
  """Flatten all dims except the batch dim into one."""
  def forward(self, x):
    return x.reshape(x.shape[0], -1)
