"""Reusable 2D convolutional blocks for the segmentation models.

All blocks accept and return image features in ``(batch, channels, height,
width)`` order. Spatial sizes are preserved by :class:`ConvBlock2D` and
doubled by :class:`TransposeConvBlock2D`.
"""

import torch
import torch.nn as nn


class ConvBlock2D(nn.Module):
    """Two-convolution feature block with an optional projected residual.

    The convolution path applies two 3x3 convolutions. Instance normalization,
    LeakyReLU, and spatial dropout follow the first convolution and the
    residual sum. When enabled, the residual path uses a 1x1 convolution to
    match the output channel count.

    Args:
        in_chans: Number of input feature channels.
        out_chans: Number of output feature channels.
        drop_prob: Dropout probability used after each activation.
        use_res: Whether to add a projected residual connection.
        leaky_negative_slope: Negative slope for the LeakyReLU activations.
    """

    def __init__(self, in_chans, out_chans, drop_prob, use_res=True, leaky_negative_slope=0.0):
        super().__init__()
        self.use_res = use_res
        self.leaky_negative_slope = leaky_negative_slope

        self.layers = nn.Sequential(
            nn.Conv2d(in_chans, out_chans, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_chans),
            nn.LeakyReLU(leaky_negative_slope, inplace=True),
            nn.Dropout2d(drop_prob),
            nn.Conv2d(out_chans, out_chans, kernel_size=3, padding=1, bias=False),
        )

        self.conv1x1 = nn.Conv2d(in_chans, out_chans, kernel_size=1, bias=False)

        self.out_layers = nn.Sequential(
            nn.InstanceNorm2d(out_chans),
            nn.LeakyReLU(leaky_negative_slope, inplace=True),
            nn.Dropout2d(drop_prob),
        )

    def forward(self, x):
        """Transform ``(B, in_chans, H, W)`` features to ``(B, out_chans, H, W)``."""
        features = self.layers(x)
        if self.use_res:
            features = features + self.conv1x1(x)
        return self.out_layers(features)


class TransposeConvBlock2D(nn.Module):
    """Upsample feature maps by two using a 2x2 transposed convolution.

    Args:
        in_chans: Number of input feature channels.
        out_chans: Number of output feature channels.
        leaky_negative_slope: Negative slope for the LeakyReLU activation.
    """

    def __init__(self, in_chans, out_chans, leaky_negative_slope=0.0):
        super().__init__()
        self.layers = nn.Sequential(
            nn.ConvTranspose2d(in_chans, out_chans, kernel_size=2, stride=2, bias=False),
            nn.InstanceNorm2d(out_chans),
            nn.LeakyReLU(leaky_negative_slope, inplace=True),
        )

    def forward(self, x):
        """Map ``(B, in_chans, H, W)`` features to ``(B, out_chans, 2H, 2W)``."""
        return self.layers(x)


class AttentionBlock2D(nn.Module):
    """Combine spatial and channel attention for 2D feature maps.

    Spatial attention is computed with a 1x1 convolution and gates each pixel.
    Channel attention is computed from the global mean absolute activation for
    each channel and gates each feature map. The two gated tensors are combined
    with an element-wise maximum.

    Args:
        num_chans: Number of channels in the input feature map.
        reduction: Reduction factor for the hidden channel-attention layer.
    """

    def __init__(self, num_chans, reduction=2):
        super().__init__()
        self.C = num_chans
        self.r = reduction
        self.sig = nn.Sigmoid()

        # Channel attention
        self.fc_ch = nn.Sequential(
            nn.Linear(self.C, self.C // self.r),
            nn.ReLU(inplace=True),
            nn.Linear(self.C // self.r, self.C),
        )
        # Spatial attention
        self.conv = nn.Conv2d(self.C, 1, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x):
        """Return attended features with the same ``(B, C, H, W)`` shape as ``x``."""
        batch_size, channels = x.shape[:2]

        # Spatial attention
        spatial_attention = self.sig(self.conv(x))
        spatial_features = spatial_attention * x

        # Channel attention
        channel_summary = torch.mean(torch.abs(x).flatten(start_dim=2), dim=2)
        channel_attention = self.sig(self.fc_ch(channel_summary)).reshape(
            batch_size, channels, 1, 1
        )
        channel_features = channel_attention * x

        return torch.max(spatial_features, channel_features)