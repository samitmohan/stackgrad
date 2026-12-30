import numpy as np

from .. import functional as F
from ..attention import scaled_dot_product_attention
from ..conv import Conv2d, ConvTranspose2d, MaxPool2d
from ..layers import GELU, BatchNorm2d, LayerNorm, Linear, normal
from ..module import Module, Sequential
from ..tensor import Tensor, cat


class ResidualBlock(Module):
  """Two 3x3 convs plus a shortcut around them. The shortcut hands the gradient back unchanged, so depth stops hurting."""
  def __init__(self, c_in, c_out, stride=1):
    super().__init__()
    self.conv1, self.norm1 = Conv2d(c_in, c_out, 3, stride, padding=1), BatchNorm2d(c_out)
    self.conv2, self.norm2 = Conv2d(c_out, c_out, 3, padding=1), BatchNorm2d(c_out)
    # the shortcut has to match the output's shape before the two can be added
    same_shape = c_in == c_out and stride == 1
    self.shortcut = None if same_shape else Sequential(Conv2d(c_in, c_out, 1, stride), BatchNorm2d(c_out))

  def forward(self, x):
    y = self.norm1(self.conv1(x)).relu()
    y = self.norm2(self.conv2(y))
    return (y + (x if self.shortcut is None else self.shortcut(x))).relu()


class ResNet(Module):
  """A small ResNet: each stage halves the image and doubles the channels, then an average over positions feeds a classifier."""
  def __init__(self, in_channels, n_classes, widths=(16, 32, 64), blocks_per_stage=2):
    super().__init__()
    self.stem, self.stem_norm = Conv2d(in_channels, widths[0], 3, padding=1), BatchNorm2d(widths[0])
    self.blocks = []
    channels = widths[0]
    for stage, width in enumerate(widths):
      for i in range(blocks_per_stage):
        stride = 2 if stage > 0 and i == 0 else 1
        self.blocks.append(ResidualBlock(channels, width, stride))
        channels = width
    self.head = Linear(channels, n_classes)

  def forward(self, x):
    x = self.stem_norm(self.stem(x)).relu()
    for block in self.blocks:
      x = block(x)
    return self.head(x.mean(axis=(2, 3)))


class EncoderBlock(Module):
  """A transformer block where every token sees every other: an image has no future to hide."""
  def __init__(self, d_model, n_heads):
    super().__init__()
    self.n_heads = n_heads
    self.norm1, self.norm2 = LayerNorm(d_model), LayerNorm(d_model)
    self.qkv, self.out = Linear(d_model, 3 * d_model), Linear(d_model, d_model)
    self.mlp = Sequential(Linear(d_model, 4 * d_model), GELU(), Linear(4 * d_model, d_model))

  def attend(self, x):
    B, T, D = x.shape
    q, k, v = self.qkv(x).reshape(B, T, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)  # each (B, H, T, D/H)
    y = scaled_dot_product_attention(q, k, v, causal=False)
    return self.out(y.transpose(1, 2).reshape(B, T, D))

  def forward(self, x):
    x = x + self.attend(self.norm1(x))
    return x + self.mlp(self.norm2(x))


class ViT(Module):
  """Vision transformer: cut the image into patches, treat each as a word, and classify from an extra token that reads them all."""
  def __init__(self, image_size, patch_size, in_channels, n_classes, d_model=64, n_layers=4, n_heads=4):
    super().__init__()
    n_patches = (image_size // patch_size) ** 2
    # a conv whose stride equals its kernel gives every patch its own window and the same linear layer
    self.patch_embed = Conv2d(in_channels, d_model, patch_size, stride=patch_size)
    self.class_token = Tensor(normal((1, 1, d_model), 0.02), requires_grad=True)
    self.positions = Tensor(normal((1, n_patches + 1, d_model), 0.02), requires_grad=True)  # attention alone can't tell order
    self.blocks = [EncoderBlock(d_model, n_heads) for _ in range(n_layers)]
    self.norm = LayerNorm(d_model)
    self.head = Linear(d_model, n_classes)

  def forward(self, x):
    patches = self.patch_embed(x)                                               # (B, D, H/P, W/P)
    B, D = patches.shape[:2]
    tokens = patches.reshape(B, D, -1).transpose(1, 2)                          # (B, n_patches, D)
    tokens = cat([self.class_token.expand(B, 1, D), tokens], axis=1) + self.positions
    for block in self.blocks:
      tokens = block(tokens)
    return self.head(self.norm(tokens)[:, 0])


class DoubleConv(Module):
  def __init__(self, c_in, c_out):
    super().__init__()
    self.conv1, self.norm1 = Conv2d(c_in, c_out, 3, padding=1), BatchNorm2d(c_out)
    self.conv2, self.norm2 = Conv2d(c_out, c_out, 3, padding=1), BatchNorm2d(c_out)

  def forward(self, x):
    x = self.norm1(self.conv1(x)).relu()
    return self.norm2(self.conv2(x)).relu()


class UNet(Module):
  """Segmentation: shrink to learn what is there, grow back to say where, with skips that carry the lost detail across."""
  def __init__(self, in_channels, n_classes, widths=(16, 32, 64)):
    super().__init__()
    self.pool = MaxPool2d(2)
    self.down = [DoubleConv(c_in, c_out) for c_in, c_out in zip((in_channels, *widths), widths)]
    wide_first = widths[::-1]
    self.up = [ConvTranspose2d(c, c // 2, 2, stride=2) for c in wide_first[:-1]]
    self.merge = [DoubleConv(c, c // 2) for c in wide_first[:-1]]  # c / 2 channels from below plus c / 2 from the skip
    self.head = Conv2d(widths[0], n_classes, 1)

  def forward(self, x):
    """(N, C, H, W) -> (N, n_classes, H, W) logits. H and W must divide by 2 for each level below the first."""
    skips = []
    for i, down in enumerate(self.down):
      x = down(x if i == 0 else self.pool(x))
      skips.append(x)
    skips.pop()  # the deepest one is x itself
    for up, merge in zip(self.up, self.merge):
      x = merge(cat([skips.pop(), up(x)], axis=1))
    return self.head(x)


class VAE(Module):
  """Encodes an image to a small Gaussian and decodes a sample of it, so nearby codes decode to similar images."""
  def __init__(self, n_pixels, hidden=256, latent=16):
    super().__init__()
    self.latent = latent
    self.encoder = Linear(n_pixels, hidden)
    self.to_mean, self.to_log_var = Linear(hidden, latent), Linear(hidden, latent)
    self.decoder = Sequential(Linear(latent, hidden), GELU(), Linear(hidden, n_pixels))

  def encode(self, x):
    h = F.gelu(self.encoder(x))
    return self.to_mean(h), self.to_log_var(h)

  def forward(self, x):
    """Returns (pixel logits, mean, log variance)."""
    mean, log_var = self.encode(x)
    # a random draw has no gradient, so draw plain noise and compute the sample from it: now mean and variance have one
    noise = mean._const(np.random.randn(*mean.shape))
    return self.decoder(mean + (0.5 * log_var).exp() * noise), mean, log_var

  @staticmethod
  def kl_loss(mean, log_var):
    """KL from the code's Gaussian to N(0, 1), per image: keeps the codes packed together so a random one decodes to something."""
    return -0.5 * (1.0 + log_var - mean ** 2 - log_var.exp()).sum(axis=-1).mean()
