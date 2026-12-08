"""EMAPEvaluator: applies the projection to a trained PET+CT segmentation model.

This file contains all the model- and data-specific assumptions. To adapt EMAP
to a different architecture or dataset, this is the only file you should need
to edit. See ../../README.md for the full list of assumptions and how to change
each one.
"""
import json
import random

import torch

from .projection import appendix_g_test


# Models whose forward takes the two modalities as separate arguments. The call
# order is (ct, pet) for all of them, matching `trainer._forward`. Every other
# model takes a single [B, 2, H, W] tensor laid out as the dataset returns it:
# channel 0 = PET, channel 1 = CT.
TWO_INPUT_MODELS = frozenset({
    "LateFusionUNet",
    "IntermediateFusionUNet",
    "EarlyIntermediateFusionUNet",
    "IntermediateFusionViTUNet",
    "MirrorUNet",
})

# First encoder conv of each architecture family, relative to a stream prefix.
# Used to read input channel counts straight off the checkpoint.
_FIRST_CONV_SUFFIXES = (
    "stem.layers.0.weight",                 # ViTUNet / IntermediateFusionViTUNet
    "down_sample_layers.0.layers.0.weight",  # Unet / MirrorUNet branch
    "down.0.layers.0.weight",                # IntermediateFusionUNet
    "down_early.0.layers.0.weight",          # EarlyIntermediateFusionUNet
)


class EMAPEvaluator:
    """Run EMAP on a trained two-modality segmentation model.

    Supported architectures (detected from the checkpoint, see `_detect_arch`):
    `Unet`, `ViTUNet`, `IntermediateFusionUNet`, `EarlyIntermediateFusionUNet`,
    `IntermediateFusionViTUNet`, `MirrorUNet`, and `LateFusionUNet` over either
    backbone.

    Two of those are additive by construction, so EMAP must reproduce the full
    model's metrics exactly and the run is a harness check rather than a
    result: `LateFusionUNet` with fusion_mode="avg", and `MirrorUNet`, whose
    eval-mode output is a function of PET alone (see ../README_mirror_unet.md).

    Default assumptions (edit this class to change them):
      - Model output: [B, 1, H, W] per-pixel binary-segmentation logits.
        For multi-class, the projection still works element-wise; only the
        thresholding at the end (sigmoid > 0.5) needs replacing with argmax.
      - Checkpoint: a bare `state_dict`, or a dict under "model_state_dict"
        or "state_dict".
      - Dataset: PETCTSliceDataset (../dataloaders.py). The dataset must
        return (image, mask) where image is [2, H, W] = [PET, CT] and mask
        is [1, H, W]. Modality A is taken as image[0:1], modality B as
        image[1:2]. To swap which channel is which modality, change the
        slice indices inside `run()`.
      - Augmentation: must be disabled (otherwise f(a_i, b_j) becomes
        non-deterministic and the projection is meaningless).
    """

    def __init__(self, config_path, ckpt_path, n_samples=500, n_repeats=1, seed=100,
                 fold=None):
        with open(config_path, "r") as f:
            self.cfg = json.load(f)
        self.n = n_samples
        self.k = n_repeats
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.chunk = self.cfg["dataloader"].get("batch_size", 8)

        self.model_name, self.model = self._init_model(ckpt_path)

        # --- Dataset ---
        from ..dataloaders import PETCTSliceDataset
        d = self.cfg["dataset"]
        self.fold = d.get("fold", 0) if fold is None else fold
        self.ds = PETCTSliceDataset(
            data_dir=d["data_dir"],
            splits_json=d["splits_json"],
            fold=self.fold,
            split="val",
            modality="both",
            target_size=tuple(d.get("target_size", [512, 512])),
            augment=False,
            seed=seed,
        )

    # ----------------------------------------------------------------- model

    def _init_model(self, ckpt_path):
        """Rebuild the trained model from `ckpt_path` and load its weights.

        `trainer.py` saves a bare `model.state_dict()` into a filename taken
        from `Trainer.model_name`, which for late fusion is the *submodel*
        class ("ViTUNet"), not the `LateFusionUNet` wrapper. Neither the file
        name nor `config["model"]["name"]` is therefore reliable, so the
        architecture is detected from the checkpoint's key prefixes and only
        the hyperparameters that the weights cannot reveal come from the config.
        """
        # Local import to avoid the top-level torchinfo summary in unet.py
        # firing on package import.
        from .. import unet

        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = self._extract_state_dict(ckpt)
        name = self._detect_arch(state_dict) or self.cfg["model"]["name"]
        m = self.cfg["model"]

        # Shared conv hyperparameters. NOTE: `leaky_negative_slope` is
        # deliberately not forwarded. trainer.py never passes it either, so
        # every trained model here uses the class default (0.0); forwarding the
        # config's 0.01 would evaluate a different function than was trained.
        common = dict(
            out_chans=m["out_chans"],
            chans=m.get("chans", 32),
            num_pool_layers=m.get("num_pool_layers", 4),
            drop_prob=m.get("drop_prob", 0.2),
            use_att=m.get("use_att", False),
            use_res=m.get("use_res", False),
        )

        if name == "LateFusionUNet":
            # Two independent single-modality streams, averaged or concatenated
            # after both produce logits. The backbone is whatever the submodel
            # keys say it is.
            vit_backbone = self._has(state_dict, "unet1.vit.")
            sub_cls = unet.ViTUNet if vit_backbone else unet.Unet
            # return_feats=True on the submodels and the wrapper, as trainer.py
            # built it. It changes no parameters, but it must be consistent:
            # `Unet.forward` returns a (logits, feat) tuple unconditionally
            # (its `return a, b if cond else a` builds a tuple either way), so a
            # wrapper with return_feats=False would try to average two tuples.
            sub_kwargs = dict(common, return_feats=True)
            if vit_backbone:
                sub_kwargs.update(self._vit_kwargs())
            unet1, unet2 = (
                sub_cls(in_chans=self._in_chans(state_dict, f"unet{i}.", 1), **sub_kwargs)
                for i in (1, 2)
            )
            # trainer.py hardcodes fusion_mode="avg"; "concat" is the only mode
            # that adds parameters to the wrapper, so the keys settle it.
            model = unet.LateFusionUNet(
                unet1=unet1,
                unet2=unet2,
                out_channels=common["out_chans"],
                fusion_mode="concat" if self._has(state_dict, "fusion.") else "avg",
                return_feats=True,
            )

        elif name == "MirrorUNet":
            # Multimodal *fission* (arXiv:2303.07126). Local import: unlike the
            # fusion models, Mirror U-Net lives outside unet.py.
            from ..mirror_unet import MirrorUNet

            # Only the arguments that shape parameters are forwarded. Phi(.)
            # (`self_supervision`, `shuffle_patch`, `noise_sigma`), the
            # shared-head routing (`shared_sees_clean_ct`) and the three loss
            # weights are all training-only -- `transform_ct` fires on
            # `self.training`, and `forward` returns `seg_logits` alone in eval
            # -- so leaving them at their defaults evaluates exactly the
            # function that was trained, the way `leaky_negative_slope` is
            # handled above.
            #
            # The auxiliary heads do carry parameters, so the checkpoint
            # settles whether they exist rather than the config.
            model = MirrorUNet(
                in_chans_ct=self._in_chans(state_dict, "enc_ct.",
                                           m.get("in_chans_ct", 1)),
                in_chans_pet=self._in_chans(state_dict, "enc_pet.",
                                            m.get("in_chans_pet", 1)),
                use_bottleneck_decoder=self._has(state_dict, "dec_btl."),
                use_classifier=self._has(state_dict, "classifier."),
                **common,
            )

        elif name == "IntermediateFusionViTUNet":
            model = unet.IntermediateFusionViTUNet(
                in_chans_ct=self._in_chans(state_dict, "ct_", 1),
                in_chans_pet=self._in_chans(state_dict, "pet_", 1),
                fusion_mode=self._fusion_mode(
                    state_dict, "bottleneck_fuser.", m.get("fusion_mode", "concat")
                ),
                **common,
                **self._vit_kwargs(),
            )

        elif name == "ViTUNet":
            # Single stream: 1 channel for a unimodal model, 2 for early fusion.
            model = unet.ViTUNet(
                in_chans=self._in_chans(state_dict, "", m.get("in_chans", 2)),
                **common,
                **self._vit_kwargs(),
            )

        elif name == "IntermediateFusionUNet":
            model = unet.IntermediateFusionUNet(
                in_chans_ct=self._in_chans(state_dict, "ct_", 1),
                in_chans_pet=self._in_chans(state_dict, "pet_", 1),
                fusion_mode=self._fusion_mode(
                    state_dict, "bottleneck_fuser.", m.get("fusion_mode", "concat")
                ),
                fuse_skips=m.get("fuse_skips", True),
                **common,
            )

        elif name == "EarlyIntermediateFusionUNet":
            model = unet.EarlyIntermediateFusionUNet(
                in_chans_ct=self._in_chans(state_dict, "ct_", 1),
                in_chans_pet=self._in_chans(state_dict, "pet_", 1),
                fusion_depth=m.get("fusion_depth", 2),
                fusion_mode=self._fusion_mode(
                    state_dict, "early_fuser.", m.get("fusion_mode", "concat")
                ),
                fuse_skips=m.get("fuse_skips", True),
                **common,
            )

        else:
            # Plain Unet (or anything else in unet.py with this signature).
            Model = getattr(unet, name)
            model = Model(
                in_chans=self._in_chans(state_dict, "", m.get("in_chans", 2)),
                **common,
            )

        try:
            model.load_state_dict(state_dict)
        except RuntimeError as e:
            raise RuntimeError(
                f"Checkpoint does not fit the detected architecture '{name}'. "
                f"Check the config's model hyperparameters against the ones used "
                f"for training.\n{e}"
            ) from e

        print(f"Loaded {name} from {ckpt_path}")
        return name, model.to(self.device).eval()

    def _vit_kwargs(self):
        """ViT encoder settings from `config["model"]["vit"]`.

        Defaults mirror `ViTUNet.__init__`, which is what trainer.py falls back
        to when a key is absent.
        """
        v = self.cfg["model"].get("vit", {})
        return dict(
            vit_name=v.get("name", "vit_base_patch16_224.augreg_in21k"),
            img_size=v.get("img_size", 256),
            freeze_blocks=v.get("freeze_blocks", 8),
            tap_indices=v.get("tap_indices"),
            drop_path_rate=v.get("drop_path_rate", 0.1),
        )

    @staticmethod
    def _extract_state_dict(ckpt):
        """Unwrap the state dict from whichever container the checkpoint uses."""
        if isinstance(ckpt, dict):
            for key in ("model_state_dict", "state_dict"):
                if key in ckpt:
                    return ckpt[key]
            return ckpt
        return {}

    @staticmethod
    def _has(state_dict, prefix):
        return any(k.startswith(prefix) for k in state_dict)

    @classmethod
    def _detect_arch(cls, state_dict):
        """Infer the model class name from checkpoint key prefixes.

        Returns None if nothing matches, in which case the caller falls back to
        `config["model"]["name"]`. Order matters: the two-stream architectures
        must be tested before the single-stream ones they are built from.
        """
        has = lambda p: cls._has(state_dict, p)

        if has("unet1.") and has("unet2."):
            return "LateFusionUNet"
        if has("ct_vit.") and has("pet_vit."):
            return "IntermediateFusionViTUNet"
        if has("enc_ct.") and has("enc_pet.") and has("bottleneck."):
            return "MirrorUNet"
        if has("ct_down_early.") and has("pet_down_early.") and has("early_fuser."):
            return "EarlyIntermediateFusionUNet"
        if has("ct_down.") and has("pet_down.") and has("bottleneck_fuser."):
            return "IntermediateFusionUNet"
        if has("vit."):
            return "ViTUNet"
        if has("down_sample_layers."):
            return "Unet"
        return None

    @staticmethod
    def _in_chans(state_dict, prefix, default):
        """Input channels of one stream, read off its first encoder conv."""
        for suffix in _FIRST_CONV_SUFFIXES:
            w = state_dict.get(prefix + suffix)
            if w is not None and w.ndim == 4:
                return w.shape[1]
        return default

    @staticmethod
    def _fusion_mode(state_dict, prefix, config_mode):
        """Recover a fuser's mode from the checkpoint, falling back to config.

        "concat" (conv) and "attention" (`_SEFuser`, whose weights live under
        `.gate.`) each add parameters under `prefix` and are distinguishable.
        "add" and "avg" are both `nn.Identity` and leave no keys, so for those
        the config has the final say.
        """
        keys = [k for k in state_dict if k.startswith(prefix)]
        if not keys:
            return config_mode if config_mode in ("add", "avg") else "avg"
        if any(".gate." in k for k in keys):
            return "attention"
        return "concat"

    def _forward(self, pet, ct):
        """One forward pass, mirroring `trainer._forward`'s argument order.

        Two-input models are called as model(ct, pet); single-input models get
        cat([pet, ct]) to match the dataset's channel order. Some models return
        a (logits, feats) tuple — `LateFusionUNet` always does, because its
        `return fused, ... if ... else fused` builds a tuple either way — so
        unwrap exactly as the trainer does.
        """
        if self.model_name in TWO_INPUT_MODELS:
            out = self.model(ct, pet)
        else:
            out = self.model(torch.cat([pet, ct], dim=1))
        return out[0] if isinstance(out, tuple) else out

    # ------------------------------------------------------------------- run

    @torch.no_grad()
    def run(self):
        from ..metrics import BatchSegmentationMetrics
        appendix_g_test()  # cheap sanity check before expensive forwards

        rng = random.Random(self.seed)
        metrics = BatchSegmentationMetrics()
        results = []

        for r in range(self.k):
            indices = rng.sample(range(len(self.ds)), self.n)
            imgs = torch.stack([self.ds[i][0] for i in indices]).to(self.device)
            masks = torch.stack([self.ds[i][1] for i in indices]).to(self.device)
            mod_a = imgs[:, 0:1]   # PET — change to imgs[:, 1:2] to swap roles
            mod_b = imgs[:, 1:2]   # CT
            N, _, H, W = mod_a.shape

            # Streaming N x N projection: never materialize the full
            # [N, N, 1, H, W] cache (~131 GB at N=500, H=W=256, fp32).
            row_sum = torch.zeros(N, 1, H, W, device=self.device)
            col_sum = torch.zeros(N, 1, H, W, device=self.device)
            total_sum = torch.zeros(1, H, W, device=self.device)
            diag = torch.zeros(N, 1, H, W, device=self.device)

            for i in range(N):
                a_i = mod_a[i:i+1]
                for j0 in range(0, N, self.chunk):
                    j1 = min(j0 + self.chunk, N)
                    pet = a_i.expand(j1 - j0, -1, -1, -1)
                    logits = self._forward(pet, mod_b[j0:j1])   # [k, 1, H, W]
                    row_sum[i] += logits.sum(dim=0)
                    col_sum[j0:j1] += logits
                    total_sum += logits.sum(dim=0)
                    if j0 <= i < j1:
                        diag[i] = logits[i - j0]

            emap_logits = row_sum / N + col_sum / N - total_sum / (N * N)

            # --- Thresholding ---
            # Binary: sigmoid > 0.5. For multi-class change to argmax along
            # the channel dim, and use a multi-class metric.
            pred_full = (torch.sigmoid(diag) > 0.5).long().cpu()
            pred_emap = (torch.sigmoid(emap_logits) > 0.5).long().cpu()
            mk = masks.cpu()

            full_m = metrics.compute_all(pred_full, mk)
            emap_m = metrics.compute_all(pred_emap, mk)
            results.append({"full": full_m, "emap": emap_m})
            print(
                f"[repeat {r+1}/{self.k}] "
                f"full dice={full_m['dice']:.4f}  emap dice={emap_m['dice']:.4f}"
            )

        avg = {"full": {}, "emap": {}}
        for key in ("dice", "precision", "recall", "hd95"):
            avg["full"][key] = sum(x["full"][key] for x in results) / self.k
            avg["emap"][key] = sum(x["emap"][key] for x in results) / self.k
        return {"per_repeat": results, "avg": avg, "n_samples": self.n, "n_repeats": self.k}
