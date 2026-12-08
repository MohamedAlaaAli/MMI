"""Batch-averaged binary segmentation metrics for torch predictions and masks."""

import numpy as np
from scipy import ndimage
from sklearn.metrics import precision_score, recall_score
import torch


class BatchSegmentationMetrics:
    """Compute Dice, precision, recall, and HD95 per sample then average.

    Both predictions and targets are expected to contain binary labels. Samples
    with two empty masks receive perfect Dice/precision/recall and zero HD95;
    HD95 skips samples where only one mask is empty.
    """

    def __init__(self, eps=1e-6):
        """Set the stabilizing epsilon used by Dice."""
        self.eps = eps

    def dice_coef(self, pred, target):
        """Return mean batch Dice; two empty masks score as 1."""
        pred_flat = pred.contiguous().view(pred.shape[0], -1).float()
        target_flat = target.contiguous().view(target.shape[0], -1).float()

        intersection = (pred_flat * target_flat).sum(dim=1)
        denominator = pred_flat.sum(dim=1) + target_flat.sum(dim=1) + self.eps

        # Dice = 1 for empty slices
        dice = torch.where(
            (target_flat.sum(dim=1) == 0) & (pred_flat.sum(dim=1) == 0),
            torch.ones_like(intersection),
            2.0 * intersection / denominator
        )
        return dice.mean().item()

    def precision(self, pred, target):
        """Return mean per-sample precision with empty-class scores defined as 1."""
        batch_size = pred.shape[0]
        prec_list = []
        for i in range(batch_size):
            p = pred[i].flatten().cpu().numpy()
            t = target[i].flatten().cpu().numpy()
            if t.sum() == 0 and p.sum() == 0:
                prec_list.append(1.0)
            else:
                prec_list.append(precision_score(t, p, zero_division=1))
        return np.mean(prec_list)

    def recall(self, pred, target):
        """Return mean per-sample recall with empty-class scores defined as 1."""
        batch_size = pred.shape[0]
        rec_list = []
        for i in range(batch_size):
            p = pred[i].flatten().cpu().numpy()
            t = target[i].flatten().cpu().numpy()
            if t.sum() == 0 and p.sum() == 0:
                rec_list.append(1.0)
            else:
                rec_list.append(recall_score(t, p, zero_division=1))
        return np.mean(rec_list)

    def hd95(self, pred, target):
        """Return mean symmetric 95th-percentile surface distance in pixels.

        Samples with a single empty mask are skipped; if no sample has two
        non-empty masks, the result is zero.
        """
        batch_size = pred.shape[0]
        hd_list = []
        for i in range(batch_size):
            p = pred[i].cpu().numpy().astype(bool)
            t = target[i].cpu().numpy().astype(bool)
            if p.ndim == 3 and p.shape[0] == 1:
                p = p[0]
            if t.ndim == 3 and t.shape[0] == 1:
                t = t[0]
            if p.sum() == 0 and t.sum() == 0:
                hd_list.append(0.0)
            elif p.sum() == 0 or t.sum() == 0:
                continue  # skip slices with one empty mask
            else:
                structure = ndimage.generate_binary_structure(p.ndim, 1)
                pred_surface = p & ~ndimage.binary_erosion(
                    p, structure=structure, border_value=0
                )
                target_surface = t & ~ndimage.binary_erosion(
                    t, structure=structure, border_value=0
                )
                pred_to_target = ndimage.distance_transform_edt(~target_surface)[pred_surface]
                target_to_pred = ndimage.distance_transform_edt(~pred_surface)[target_surface]
                distances = np.concatenate((pred_to_target, target_to_pred))
                hd_list.append(float(np.percentile(distances, 95)))
        if len(hd_list) == 0:
            return 0.0
        return float(np.mean(hd_list))

    def compute_all(self, pred, target):
        """Return all supported metrics as a name-to-score dictionary."""
        return {
            "dice": self.dice_coef(pred, target),
            "precision": self.precision(pred, target),
            "recall": self.recall(pred, target),
            "hd95": self.hd95(pred, target)
        }