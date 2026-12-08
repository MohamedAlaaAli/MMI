"""Configuration-driven training loop for the repository's segmentation models.

The trainer builds a model, dataloaders, loss, optimizer, and checkpoint path
from a JSON config, then logs training and validation results to Weights &
Biases.
"""

import os
import random
import json
import math

import numpy as np
import wandb
from tqdm import trange, tqdm

import torch
import torch.nn as nn
import torch.optim as optim

from .dataloaders import get_dataloaders
from .losses import BoundaryDoULoss, DiceBCELoss
from .metrics import BatchSegmentationMetrics
from .unet import (
    EarlyIntermediateFusionUNet,
    IntermediateFusionUNet,
    IntermediateFusionViTUNet,
    LateFusionUNet,
    Unet,
    ViTUNet,
)
from .mirror_unet import MirrorUNet


class Trainer:
    """Assemble and run one configured segmentation training experiment."""

    def __init__(self, config_path):
        """Build model and training components from a JSON config path.

        Args:
            config_path: Path to the experiment configuration file.
        """

        with open(config_path, "r") as f:
            self.config = json.load(f)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Seed
        seed = self.config["dataloader"].get("seed", 100)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        self.fusion = self.config["model"].get("fusion", "none")

        # Mirror U-Net is multimodal *fission*, so it is selected by model name
        # and deliberately kept off the `fusion` taxonomy below. It reuses the
        # two-input (ct, pet) data path; its auxiliary heads are training-only
        # and never reach the eval/metrics path.
        if self.config["model"].get("name") == "MirrorUNet":
            mirror_cfg = self.config["model"]
            self.model = MirrorUNet(
                in_chans_ct=mirror_cfg.get("in_chans_ct", 1),
                in_chans_pet=mirror_cfg.get("in_chans_pet", 1),
                out_chans=mirror_cfg.get("out_chans", 1),
                chans=mirror_cfg.get("chans", 32),
                num_pool_layers=mirror_cfg.get("num_pool_layers", 4),
                drop_prob=mirror_cfg.get("drop_prob", 0.2),
                use_att=mirror_cfg.get("use_att", False),
                use_res=mirror_cfg.get("use_res", False),
                self_supervision=mirror_cfg.get("self_supervision", "shuffle"),
                shuffle_patch=mirror_cfg.get("shuffle_patch", 16),
                noise_sigma=mirror_cfg.get("noise_sigma", 0.1),
                use_bottleneck_decoder=mirror_cfg.get("use_bottleneck_decoder", True),
                use_classifier=mirror_cfg.get("use_classifier", True),
                shared_sees_clean_ct=mirror_cfg.get("shared_sees_clean_ct", True),
                lambda_seg=mirror_cfg.get("lambda_seg", 1.0),
                lambda_rec=mirror_cfg.get("lambda_rec", 2e-4),
                lambda_class=mirror_cfg.get("lambda_class", 2e-3),
            ).to(self.device)
            self.model_name = "MirrorUNet"

        elif self.fusion == "intermediate":
            if self.config["model"].get("encoder", "cnn") == "vit":
                vit_cfg = self.config["model"].get("vit", {})
                self.model = IntermediateFusionViTUNet(
                    in_chans_ct=self.config["model"].get("in_chans_ct", 1),
                    in_chans_pet=self.config["model"].get("in_chans_pet", 1),
                    out_chans=self.config["model"].get("out_chans", 1),
                    chans=self.config["model"].get("chans", 32),
                    num_pool_layers=self.config["model"].get("num_pool_layers", 4),
                    drop_prob=self.config["model"].get("drop_prob", 0.2),
                    use_att=self.config["model"].get("use_att", False),
                    use_res=self.config["model"].get("use_res", False),
                    fusion_mode=self.config["model"].get("fusion_mode", "concat"),
                    vit_name=vit_cfg.get("name", "vit_base_patch16_224.augreg_in21k"),
                    img_size=vit_cfg.get("img_size", 256),
                    freeze_blocks=vit_cfg.get("freeze_blocks", 8),
                    tap_indices=vit_cfg.get("tap_indices"),
                    drop_path_rate=vit_cfg.get("drop_path_rate", 0.1),
                ).to(self.device)
                self.model_name = "IntermediateFusionViTUNet"
            else:
                self.model = IntermediateFusionUNet(
                    in_chans_ct=self.config["model"].get("in_chans_ct", 1),
                    in_chans_pet=self.config["model"].get("in_chans_pet", 1),
                    out_chans=self.config["model"].get("out_chans", 1),
                    chans=self.config["model"].get("chans", 32),
                    num_pool_layers=self.config["model"].get("num_pool_layers", 4),
                    drop_prob=self.config["model"].get("drop_prob", 0.2),
                    use_att=self.config["model"].get("use_att", False),
                    use_res=self.config["model"].get("use_res", False),
                    fusion_mode=self.config["model"].get("fusion_mode", "concat"),
                    fuse_skips=self.config["model"].get("fuse_skips", True),
                ).to(self.device)
                self.model_name = "IntermediateFusionUNet"

        elif self.fusion == "early_intermediate":
            self.model = EarlyIntermediateFusionUNet(
                in_chans_ct=self.config["model"].get("in_chans_ct", 1),
                in_chans_pet=self.config["model"].get("in_chans_pet", 1),
                out_chans=self.config["model"].get("out_chans", 1),
                chans=self.config["model"].get("chans", 32),
                num_pool_layers=self.config["model"].get("num_pool_layers", 4),
                fusion_depth=self.config["model"].get("fusion_depth", 2),
                drop_prob=self.config["model"].get("drop_prob", 0.2),
                use_att=self.config["model"].get("use_att", False),
                use_res=self.config["model"].get("use_res", False),
                fusion_mode=self.config["model"].get("fusion_mode", "concat"),
                fuse_skips=self.config["model"].get("fuse_skips", True),
            ).to(self.device)
            self.model_name = "EarlyIntermediateFusionUNet"

        else:
            self.model_name = self.config["model"].get("name", "Unet")
            if self.model_name not in globals():
                raise ValueError(
                    f"Model {self.model_name} not found. "
                    "Make sure it's imported or defined."
                )
            ModelClass = globals()[self.model_name]

            model_kwargs = dict(
                in_chans=self.config["model"].get("in_chans", 1),
                out_chans=self.config["model"].get("out_chans", 1),
                chans=self.config["model"].get("chans", 32),
                num_pool_layers=self.config["model"].get("num_pool_layers", 4),
                drop_prob=self.config["model"].get("drop_prob", 0.2),
                use_att=self.config["model"].get("use_att", False),
                use_res=self.config["model"].get("use_res", False),
                return_feats=self.config["model"].get("return_feats", False),
            )
            if self.model_name == "ViTUNet":
                vit_cfg = self.config["model"].get("vit", {})
                model_kwargs.update(
                    vit_name=vit_cfg.get("name", "vit_base_patch16_224.augreg_in21k"),
                    img_size=vit_cfg.get("img_size", 256),
                    freeze_blocks=vit_cfg.get("freeze_blocks", 8),
                    tap_indices=vit_cfg.get("tap_indices"),
                    drop_path_rate=vit_cfg.get("drop_path_rate", 0.1),
                )

            self.model = ModelClass(**model_kwargs).to(self.device)

            if self.fusion == "late":
                model_pet = self.model
                model_ct = ModelClass(**model_kwargs).to(self.device)
                self.model = LateFusionUNet(
                    model_pet, model_ct, 1, fusion_mode="avg", return_feats=True
                ).to(self.device)

        # -----------------------------
        # Dataloaders
        # -----------------------------
        self.train_loader, self.val_loader = get_dataloaders(
            data_dir=self.config["dataset"].get("data_dir"),
            splits_json=self.config["dataset"].get("splits_json"),
            fold=self.config["dataset"].get("fold", 0),
            modality=self.config["dataset"].get("modality", "both"),
            batch_size=self.config["dataloader"].get("batch_size", 8),
            num_workers=self.config["dataloader"].get("num_workers", 4),
            seed=seed,
        )

        # -----------------------------
        # Loss
        # -----------------------------
        self.loss_name = self.config["training"].get("loss", "DiceBCELoss")

        if self.loss_name == "DiceBCELoss":
            self.criterion = DiceBCELoss().to(self.device)
        elif self.loss_name == "BoundaryDoULoss":
            # n_classes only matters for multi-channel logits. Every model here
            # emits out_chans=1, so BoundaryDoULoss takes its sigmoid branch and
            # the argument is inert -- kept to match the reference call.
            self.criterion = BoundaryDoULoss(n_classes=2).to(self.device)
        else:
            raise ValueError(f"Unknown loss {self.loss_name}")

        # -----------------------------
        # Optimizer + scheduler
        # -----------------------------
        if isinstance(self.model, LateFusionUNet):
            has_param_groups = hasattr(self.model.unet1, "get_param_groups") and hasattr(
                self.model.unet2, "get_param_groups"
            )
        else:
            has_param_groups = hasattr(self.model, "get_param_groups")

        self.scheduler = None

        if has_param_groups:
            opt_cfg = self.config.get("optimizer", {})
            llrd_kwargs = dict(
                vit_lr=opt_cfg.get("vit_lr", 1e-5),
                decoder_lr=opt_cfg.get("decoder_lr", 1e-4),
                llrd_decay=opt_cfg.get("llrd_decay", 0.75),
                weight_decay=opt_cfg.get("weight_decay", 0.05),
            )

            if isinstance(self.model, LateFusionUNet):
                param_groups = self.model.unet1.get_param_groups(
                    **llrd_kwargs
                ) + self.model.unet2.get_param_groups(**llrd_kwargs)

                fusion_named = [
                    (n, p) for n, p in self.model.named_parameters() if n.startswith("fusion.")
                ]
                decay = [p for n, p in fusion_named if p.requires_grad and p.ndim > 1]
                no_decay = [p for n, p in fusion_named if p.requires_grad and p.ndim <= 1]
                if decay:
                    param_groups.append(
                        {"params": decay, "lr": llrd_kwargs["decoder_lr"],
                         "weight_decay": llrd_kwargs["weight_decay"]}
                    )
                if no_decay:
                    param_groups.append(
                        {"params": no_decay, "lr": llrd_kwargs["decoder_lr"], "weight_decay": 0.0}
                    )
            else:
                param_groups = self.model.get_param_groups(**llrd_kwargs)

            betas = tuple(opt_cfg.get("betas", [0.9, 0.999]))
            self.optimizer = optim.AdamW(param_groups, betas=betas)

            epochs = self.config["training"].get("epochs", 50)
            total_steps = max(1, epochs * len(self.train_loader))
            warmup_steps = max(1, round(opt_cfg.get("warmup_ratio", 0.05) * total_steps))
            min_lr = opt_cfg.get("min_lr", 1e-6)

            def make_lr_lambda(peak_lr):
                """Create a warmup-plus-cosine schedule for one parameter group."""
                min_ratio = min_lr / peak_lr

                def lr_lambda(step):
                    """Return the learning-rate multiplier for a scheduler step."""
                    if step < warmup_steps:
                        return (step + 1) / warmup_steps
                    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
                    cosine = 0.5 * (1 + math.cos(math.pi * progress))
                    return min_ratio + (1 - min_ratio) * cosine

                return lr_lambda

            lr_lambdas = [make_lr_lambda(g["lr"]) for g in self.optimizer.param_groups]
            self.scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambdas)
        else:
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.config.get("lr", 1e-5),
            )

        # -----------------------------
        # WandB
        # -----------------------------
        wandb.init(
            project=self.config["logging"].get("project", "MMI"),
            config=self.config,
            name=self.config["logging"].get("experiment_name", None),
        )
        wandb.watch(self.model, log="all", log_freq=50)

        log_cfg = self.config.get("logging", {})
        self.save_best_dir = log_cfg.get("ckpt_dir") or self.config.get("ckpt_dir", "ckpts")
        os.makedirs(self.save_best_dir, exist_ok=True)

        # The checkpoint name must be unique per run: model_name alone collides
        # across folds, and across fusion variants that share a model class
        # (early and late ViT fusion are both "ViTUNet").
        run_tag = log_cfg.get("experiment_name") or "_".join(
            part
            for part in (
                self.model_name,
                self.fusion if self.fusion != "none" else None,
                f"fold_{self.config['dataset'].get('fold', 0)}",
            )
            if part
        )
        self.save_best_path = os.path.join(self.save_best_dir, f"{run_tag}_best_model.pth")
        print(f"Best-model checkpoint path: {self.save_best_path}")

    def _compute_loss(self, out, y):
        """Return (loss, components) where components is None for scalar losses.

        BoundaryDoULoss is a weighted sum of a boundary term and a focal-Tversky
        term; `forward_components` exposes both so they can be logged separately
        without changing what is optimized (`combined` is exactly what
        `forward` returns).
        """
        if isinstance(self.criterion, BoundaryDoULoss):
            components = self.criterion.forward_components(out.float(), y)
            return components["combined"], components
        return self.criterion(out, y), None

    def _forward(self, x):
        """
        Split CT/PET channels and call the model appropriately.
        For late, intermediate, and early_intermediate fusion, x is expected to have shape
        [B, 2, H, W] with channel 0 = PET and channel 1 = CT.
        """
        if (self.fusion in ("late", "intermediate", "early_intermediate")
                or self.model_name == "MirrorUNet"):
            x_pet = x[:, 0:1, ...]
            x_ct  = x[:, 1:2, ...]
            out = self.model(x_ct, x_pet)
        else:
            out = self.model(x)
        return out[0] if isinstance(out, tuple) else out


    def train_one_epoch(self, epoch):
        """Run one training pass and return the mean batch loss."""
        self.model.train()
        running_loss = 0.0

        total_epochs = self.config.get("training", {}).get("epochs", 50)
        loop = tqdm(
            self.train_loader,
            desc=f"Epoch [{epoch + 1}/{total_epochs}]",
            leave=False,
        )

        for batch_idx, (x, y) in enumerate(loop):
            x, y = x.to(self.device), y.to(self.device)

            self.optimizer.zero_grad()
            out = self._forward(x)
            loss, loss_components = self._compute_loss(out, y)
            if self.model_name == "MirrorUNet":
                loss = self.model.mirror_loss(loss, y)
            loss.backward()
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            running_loss += loss.item()

            loop.set_postfix({"loss": f"{loss.item():.4f}"})

            if batch_idx % 10 == 0:
                log_dict = {"train_loss": loss.item(), "epoch": epoch}
                if loss_components is not None:
                    log_dict["train_boundary_dou_loss"] = loss_components["boundary_dou"].item()
                    log_dict["train_focal_tversky_loss"] = loss_components["focal_tversky"].item()
                wandb.log(log_dict)

        return running_loss / len(self.train_loader)

    @torch.no_grad()
    def validate(self, epoch):
        """Evaluate one epoch, log segmentation metrics, and return mean loss."""
        self.model.eval()
        val_loss = 0.0
        val_boundary_dou, val_focal_tversky = 0.0, 0.0
        metrics = BatchSegmentationMetrics()

        dice_sum, prec_sum, rec_sum, hd95_sum = 0.0, 0.0, 0.0, 0.0
        n_batches = 0

        for x, y in tqdm(
            self.val_loader, desc=f"Validation Epoch {epoch + 1}", leave=False
        ):
            x, y = x.to(self.device), y.to(self.device)
            out = self._forward(x)

            loss, loss_components = self._compute_loss(out, y)
            val_loss += loss.item()
            if loss_components is not None:
                val_boundary_dou += loss_components["boundary_dou"].item()
                val_focal_tversky += loss_components["focal_tversky"].item()

            # out_chans is 1 everywhere in this repo, so the foreground decision
            # is sigmoid > 0.5. The reference's argmax applies only to
            # two-channel logits and would be all-background here.
            pred_bin = (torch.sigmoid(out) > 0.5).long()
            batch_metrics = metrics.compute_all(pred_bin.cpu(), y.cpu())

            dice_sum += batch_metrics["dice"]
            prec_sum += batch_metrics["precision"]
            rec_sum  += batch_metrics["recall"]
            hd95_sum += batch_metrics["hd95"]
            n_batches += 1

        val_loss /= len(self.val_loader)
        metric_dict = {
            "dice":      dice_sum / n_batches,
            "precision": prec_sum / n_batches,
            "recall":    rec_sum  / n_batches,
            "hd95":      hd95_sum / n_batches,
        }

        log_dict = {"val_loss": val_loss, "epoch": epoch}
        if isinstance(self.criterion, BoundaryDoULoss):
            log_dict["val_boundary_dou_loss"] = val_boundary_dou / n_batches
            log_dict["val_focal_tversky_loss"] = val_focal_tversky / n_batches
        log_dict.update(metric_dict)
        wandb.log(log_dict)

        print(
            f"Epoch [{epoch + 1}] Val Loss: {val_loss:.4f} | "
            f"Dice: {metric_dict['dice']:.4f} | "
            f"Precision: {metric_dict['precision']:.4f} | "
            f"Recall: {metric_dict['recall']:.4f} | "
            f"HD95: {metric_dict['hd95']:.4f}"
        )

        return val_loss

    def fit(self):
        """Train until completion or early stopping, saving the best checkpoint."""
        epochs = self.config["training"].get("epochs", 50)
        best_val = float("inf")
        patience = 10
        no_improve_counter = 0

        for epoch in trange(epochs, desc="Training Epochs", unit="epoch"):
            train_loss = self.train_one_epoch(epoch)
            val_loss   = self.validate(epoch)

            print(
                f"Epoch [{epoch + 1}/{epochs}] "
                f"Train Loss: {train_loss:.4f}  Val Loss: {val_loss:.4f}"
            )

            if val_loss < best_val:
                best_val = val_loss
                no_improve_counter = 0
                torch.save(self.model.state_dict(), self.save_best_path)
                print("Saved best model!")
            else:
                no_improve_counter += 1
                print(f"No improvement for {no_improve_counter}/{patience} epochs.")

            if no_improve_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch + 1}")
                break