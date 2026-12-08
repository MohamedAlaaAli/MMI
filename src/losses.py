"""Binary segmentation losses used by the training and auxiliary objectives."""

import numpy as np
from scipy import ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F


def _prepare_binary_target(target: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """Validate binary labels and return class indices on the logits' device."""
    if logits.ndim < 3 or logits.shape[1] not in (1, 2):
        raise ValueError(
            f"Expected one- or two-channel segmentation logits, got {tuple(logits.shape)}"
        )
    if target.ndim == logits.ndim and target.shape[1] == 1:
        target = target[:, 0]
    expected_shape = logits.shape[:1] + logits.shape[2:]
    if target.shape != expected_shape:
        raise ValueError(
            f"Expected targets with shape {tuple(expected_shape)} or a singleton channel, "
            f"got {tuple(target.shape)}"
        )
    if torch.any((target != 0) & (target != 1)):
        raise ValueError("Binary segmentation targets must contain only 0 and 1")
    return target.to(device=logits.device, dtype=torch.long)


# ======================
# nnU-Net style Dice Loss with optional mask-empty weighting
# ======================
class DiceLoss(nn.Module):
    """
    Soft Dice loss for binary segmentation, optionally ignoring empty targets.

    The returned scalar is ``1 - mean(Dice)``. One-channel logits use sigmoid;
    two-channel logits use the foreground softmax probability.
    """
    def __init__(self, smooth=1e-5, ignore_empty=False):
        """
        Args:
            smooth (float): Smoothing factor to avoid division by zero.
            ignore_empty (bool): If True, slices with empty masks are ignored in the loss.
        """
        super().__init__()
        self.smooth = smooth
        self.ignore_empty = ignore_empty

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        """
        Args:
            pred: One- or two-class logits (N, C, H, W) or (N, C, D, H, W)
            target: Binary ground truth mask, with or without a singleton channel
        Returns:
            Dice loss for the foreground class (scalar)
        """
        target = _prepare_binary_target(target, pred)
        if pred.shape[1] == 1:
            probabilities = torch.sigmoid(pred[:, 0])
        else:
            probabilities = torch.softmax(pred, dim=1)[:, 1]

        pred_flat = probabilities.flatten(1)
        target_flat = target.to(dtype=probabilities.dtype).flatten(1)

        intersection = (pred_flat * target_flat).sum(1)
        union = pred_flat.sum(1) + target_flat.sum(1)
        dice_score = (2.0 * intersection + self.smooth) / (union + self.smooth)

        if self.ignore_empty:
            # Only keep slices with any foreground
            mask = target_flat.sum(1) > 0
            if mask.sum() == 0:
                return pred.sum() * 0.0
            dice_score = dice_score[mask]

        loss = 1 - dice_score.mean()
        return loss


# ======================
# Dice + BCE loss (nnU-Net style)
# ======================
class DiceBCELoss(nn.Module):
    """
    Combination of a logits-based classification loss and foreground Dice.
    Uses BCE for one output channel and cross-entropy for two output channels.
    """
    def __init__(self, bce_weight=1.0, dice_weight=1.0, smooth=1e-5, ignore_empty=False):
        """Set weights for the classification and Dice terms."""
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.dice_loss = DiceLoss(smooth=smooth, ignore_empty=ignore_empty)
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        """Combine foreground Dice with BCE or cross-entropy from logits."""
        target = _prepare_binary_target(target, pred)
        dice = self.dice_loss(pred, target)
        if pred.shape[1] == 1:
            classification = self.bce_loss(
                pred, target.unsqueeze(1).to(dtype=pred.dtype)
            )
        else:
            classification = F.cross_entropy(pred, target)
        return self.dice_weight * dice + self.bce_weight * classification


class FocalTverskyLoss(nn.Module):
    """Focal Tversky loss for one- or two-channel binary segmentation logits.

    Args:
        alpha: Weight for false positives in the Tversky denominator.
        beta: Weight for false negatives in the Tversky denominator.
        gamma: Focal exponent applied to ``1 - Tversky``.
        smooth: Stabilizing constant added to the numerator and denominator.
    """

    def __init__(self, alpha=0.3, beta=0.7, gamma=4.0 / 3.0, smooth=1e-6):
        """Store Tversky weights and focal parameters."""
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        """Return the mean focal Tversky loss over the batch."""
        target = _prepare_binary_target(target, logits)
        if logits.shape[1] == 1:
            probabilities = torch.sigmoid(logits[:, 0])
        else:
            probabilities = torch.softmax(logits, dim=1)[:, 1]

        target = target.to(dtype=probabilities.dtype)
        dimensions = tuple(range(1, probabilities.ndim))
        true_positive = (probabilities * target).sum(dim=dimensions)
        false_positive = (probabilities * (1 - target)).sum(dim=dimensions)
        false_negative = ((1 - probabilities) * target).sum(dim=dimensions)

        tversky = (true_positive + self.smooth) / (
            true_positive
            + self.alpha * false_positive
            + self.beta * false_negative
            + self.smooth
        )
        return (1 - tversky).clamp_min(0).pow(self.gamma).mean()


class BoundaryDoULoss(nn.Module):
    """Combine boundary-aware DoU loss with focal Tversky loss.

    One-channel logits use the binary sigmoid path; ``n_classes`` applies to
    the optional multi-channel path.
    """

    def __init__(self, n_classes=2):
        """Initialize the class count and equally weighted loss components."""
        super(BoundaryDoULoss, self).__init__()
        self.n_classes = n_classes
        self.boundary_weight = 0.5
        self.focal_tversky_weight = 0.5
        self.focal_tversky_loss = FocalTverskyLoss()

    def _one_hot_encoder(self, input_tensor):
        """Convert ``(B, H, W)`` class indices to ``(B, C, H, W)`` masks."""
        return F.one_hot(input_tensor.long(), num_classes=self.n_classes).permute(0, 3, 1, 2).float()

    def _adaptive_size(self, score, target):
        """Compute the adaptive boundary-overlap loss for one class."""
        target = target.to(dtype=score.dtype)
        kernel = torch.tensor(
            [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
            dtype=target.dtype,
            device=target.device,
        ).view(1, 1, 3, 3)
        neighbors = F.conv2d(target.unsqueeze(1), kernel, padding=1).squeeze(1)
        boundary = neighbors * target
        boundary[boundary == 5] = 0
        C = torch.count_nonzero(boundary)
        S = torch.count_nonzero(target)
        smooth = 1e-5
        alpha = 1 - (C + smooth) / (S + smooth)
        alpha = 2 * alpha - 1

        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        alpha = torch.clamp(alpha, max=0.8)
        loss = (z_sum + y_sum - 2 * intersect + smooth) / (z_sum + y_sum - (1 + alpha) * intersect + smooth)

        return loss

    def forward_components(self, inputs, target):
        """Return boundary, focal-Tversky, and combined scalar loss terms."""
        if inputs.ndim != 4:
            raise ValueError(f"Expected 4D logits [B, C, H, W], got {tuple(inputs.shape)}")

        if target.ndim == 4 and target.shape[1] == 1:
            target = target[:, 0]
        if target.ndim != 3 or target.shape != inputs.shape[:1] + inputs.shape[2:]:
            raise ValueError(
                f"Expected targets [B, H, W] or [B, 1, H, W] matching logits, "
                f"got {tuple(target.shape)} for logits {tuple(inputs.shape)}"
            )

        target = target.long()
        if inputs.shape[1] == 1:
            target = (target != 0).to(dtype=inputs.dtype)
            foreground = torch.sigmoid(inputs[:, 0])
            foreground_loss = self._adaptive_size(foreground, target)
            background_loss = self._adaptive_size(1 - foreground, 1 - target)
            boundary_loss = (foreground_loss + background_loss) / 2
            target = target.long()
        else:
            if inputs.shape[1] != self.n_classes:
                raise ValueError(
                    f"Expected 1 or {self.n_classes} output channels, got {inputs.shape[1]}"
                )
            if torch.any((target < 0) | (target >= self.n_classes)):
                raise ValueError(f"Targets must be class indices in [0, {self.n_classes - 1}]")

            probabilities = torch.softmax(inputs, dim=1)
            one_hot_target = self._one_hot_encoder(target)
            boundary_loss = sum(
                self._adaptive_size(probabilities[:, class_idx], one_hot_target[:, class_idx])
                for class_idx in range(self.n_classes)
            ) / self.n_classes

        focal_tversky = self.focal_tversky_loss(inputs, target)
        combined = (
            self.boundary_weight * boundary_loss
            + self.focal_tversky_weight * focal_tversky
        )
        return {
            "boundary_dou": boundary_loss,
            "focal_tversky": focal_tversky,
            "combined": combined,
        }

    def forward(self, inputs, target):
        """Return the combined loss used for optimization."""
        return self.forward_components(inputs, target)["combined"]

class MultiLesionCentroidLoss2D(nn.Module):
    """Measure predicted-vs-target lesion centroids in size-specific ROIs.

    Ground-truth connected components are grouped as small, medium, or large
    by pixel area. Predictions are expected to be foreground probabilities.
    """

    def __init__(
        self,
        small_max_area=64,
        medium_max_area=256,
        roi_radius=8,
        eps=1e-6,
    ):
        """Set lesion-size thresholds, ROI dilation radius, and epsilon."""
        super().__init__()

        self.small_max_area = small_max_area
        self.medium_max_area = medium_max_area
        self.roi_radius = roi_radius
        self.eps = eps

        self.categories = ["small", "medium", "large"]

    def forward(self, pred, target):
        """Return centroid losses, lesion ROIs, and per-size lesion counts.

        Args:
            pred: Foreground probabilities with shape ``(B, 1, H, W)``.
            target: Binary masks with the same shape as ``pred``.

        Returns:
            Tuple of per-category loss scalars, boolean ROI masks, and lesion
            counts for small, medium, and large ground-truth components.
        """

        if pred.ndim != 4 or pred.shape[1] != 1:
            raise ValueError(f"Expected foreground probabilities [B, 1, H, W], got {tuple(pred.shape)}")
        if target.shape != pred.shape:
            raise ValueError(f"Expected targets with shape {tuple(pred.shape)}, got {tuple(target.shape)}")

        B, _, H, W = pred.shape
        device = pred.device

        y, x = torch.meshgrid(
            torch.arange(H, device=device),
            torch.arange(W, device=device),
            indexing="ij"
        )

        x = x.float()
        y = y.float()

        losses = {c: [] for c in self.categories}
        roi_masks = {
            c: torch.zeros(
                B, 1, H, W,
                dtype=torch.bool,
                device=device
            )
            for c in self.categories
        }

        counts = {c: 0 for c in self.categories}

        # Connected-component extraction is non-differentiable,
        # but only applied to ground-truth masks.
        for b in range(B):

            gt = target[b, 0].detach().cpu().numpy()
            components, n_components = ndimage.label(gt > 0)

            for k in range(1, n_components + 1):

                component = components == k
                area = int(component.sum())

                if area == 0:
                    continue

                if area <= self.small_max_area:
                    category = "small"

                elif area <= self.medium_max_area:
                    category = "medium"

                else:
                    category = "large"

                coords = np.argwhere(component)

                cy, cx = coords.mean(axis=0)

                # Construct a local ROI using component dilation.
                roi = ndimage.binary_dilation(
                    component,
                    iterations=self.roi_radius
                )

                roi = torch.as_tensor(
                    roi,
                    device=device,
                    dtype=torch.bool
                )

                roi_masks[category][b, 0] |= roi

                # Ground-truth centroid
                cx = torch.as_tensor(cx, device=device)
                cy = torch.as_tensor(cy, device=device)

                # Predicted soft centroid within lesion ROI
                p = pred[b, 0] * roi.float()

                mass = p.sum() + self.eps

                pred_cx = (p * x).sum() / mass
                pred_cy = (p * y).sum() / mass

                center_loss = (
                    (pred_cx - cx).pow(2) +
                    (pred_cy - cy).pow(2)
                ) / (H**2 + W**2)

                losses[category].append(center_loss)
                counts[category] += 1

        # Aggregate independently for each category.
        zero = pred.sum() * 0.0

        losses = {
            c: torch.stack(losses[c]).mean()
            if len(losses[c]) > 0 else zero
            for c in self.categories
        }

        return losses, roi_masks, counts