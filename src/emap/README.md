# EMAP

Empirical Multimodally-Additive Projection (Hessel & Lee, EMNLP 2020). Given a trained two-modality model `f(a, b)`, EMAP returns the closest additive function `f̂(a, b) = g(a) + h(b)`. If `f̂`'s metrics match `f`'s, the model isn't using cross-modal interactions.

## Files

- `projection.py` -> pure math, model-agnostic.
- `evaluator.py` -> model/data-specific. **Edit this file to adapt EMAP.**
- `run.py` -> using CLI.

## Usage

Run from the repo root (the evaluator imports model, data, and metrics modules
from the `src` package) and on a GPU node — on a login node `torch.cuda` is
unavailable and the evaluator falls back to CPU, where N² forwards will not
finish.

```bash
python -m src.emap.run --config <config.json> --ckpt <ckpt.pth> --n 500 --k 3
```

### Batch scripts

One sbatch script per model, each looping over its folds, logging the whole run
to `logs/emap/<tag>_fold<F>_n<N>_k<K>_<stamp>.log` as well as to the SLURM job
log, and printing a Full-vs-EMAP summary at the end:

```bash
# PSMA -- one script per model, each with its own checkpoint-inventory notes
sbatch run_emap_mirror_unet.sh         # Mirror U-Net (v3), folds 0, 1, 2
sbatch run_emap_vit_early.sh           # ViT early fusion, folds 1, 2
sbatch run_emap_vit_intermediate.sh    # ViT intermediate fusion, folds 1, 2
sbatch run_emap_vit_late.sh            # ViT late fusion, folds 1, 2

# autoPET FDG -- one parameterized script, uniform config/checkpoint pairing
scripts/fdg/submit_emap.sh             # all 7 fusion families, folds 0, 1, 2
```

Each takes an optional fold argument (`sbatch run_emap_vit_early.sh 2`) and
honours `N=` / `K=` overrides. A fold whose checkpoint is missing is skipped
with a message, not silently.

(`run_emap_vit.sh` is the earlier one-shot script. Its "late fusion" row points
at an early-fusion checkpoint — see the table below — so prefer the per-model
scripts.)

### autoPET FDG runs

The FDG side needs no inventory table. Every run came from
`configs/fdg/<family>_fold_<k>.json` into
`checkpoints_fdg/fdg_<family>_fold_<k>_best_model.pth`, so the config's fold
always matches the checkpoint's and EMAP scores on slices the model never saw.
One script covers all of it:

```bash
scripts/fdg/submit_emap.sh                      # one job per fusion family, folds 0-2
scripts/fdg/submit_emap.sh vit_early vit_late   # a subset
sbatch scripts/fdg/emap.sh unet_early 2         # a single family/fold
N=100 K=1 scripts/fdg/submit_emap.sh            # quicker pass
```

Per-fold logs land in `logs/emap/fdg_emap_<family>_fold<F>_n<N>_k<K>_<stamp>.log`.

**The four unimodal FDG families are excluded, by definition rather than by
omission.** EMAP projects `f(a, b)` onto `g(a) + h(b)`; a PET-only or CT-only
model *is* `g(a)`, so it is already additive and the projection has nothing to
remove. `scripts/fdg/emap.sh` refuses them with that message rather than
producing a meaningless EMAP == Full row. (They would also fail mechanically:
the evaluator feeds single-input models `cat([pet, ct])`, which a 1-channel
checkpoint cannot accept.)

### PSMA checkpoint inventory

Fold is the one recorded in each run's wandb config, **not** the one its
directory name suggests. `--fold N` overrides the config's dataset fold; the
config's fold decides which val split EMAP scores on, so a mismatched pairing
scores on slices the checkpoint was trained on.

| model | fold | config | checkpoint |
| ----- | ---- | ------ | ---------- |
| Mirror U-Net (v3)       | 0 | `configs/mirror_unet_fold_0.json`          | `checkpoints/mirror_unet_v3_fold_0_best_model.pth` |
| Mirror U-Net (v3)       | 1 | `configs/mirror_unet_fold_1.json`          | `checkpoints/mirror_unet_v3_fold_1_best_model.pth` |
| Mirror U-Net (v3)       | 2 | `configs/mirror_unet_fold_2.json`          | `checkpoints/mirror_unet_v3_fold_2_best_model.pth` |
| ViT early fusion        | 0 | `configs/vit_early_fusion.json`            | `ckpts_fold_2/early_ViTUNet_best_model_0.pth` — fold **0** despite the directory name |
| ViT early fusion        | 1 | `configs/vit_early_fusion.json`            | `ckpts_vit_nov15/early_ViTUNet_best_model_fold_1_ep13.pth` |
| ViT early fusion        | 2 | `configs/vit_early_fusion_fold_2.json`     | `checkpoints/vit_unet_early_fusion_fold_2_best_model.pth` |
| ViT intermediate fusion | 0 | `configs/vit_intermediate_fusion.json`     | `ckpts_fold_intermediate/IntermediateFusionViTUNet_best_model_0.pth` |
| ViT intermediate fusion | 1 | `configs/vit_intermediate_fusion.json`     | `ckpts_fold_intermediate/IntermediateFusionViTUNet_best_model_1.pth` |
| ViT intermediate fusion | 2 | `configs/vit_intermediate_fusion_fold_2.json` | `ckpts_vit_nov15/IntermediateFusionViTUNet_best_model_fold_2.pth` |
| ViT late fusion         | 0 | `configs/vit_late_fusion.json`             | `ckpts_fold_late/late_ViTUNet_best_model_0.pth` |
| ViT late fusion         | 1 | `configs/vit_late_fusion.json`             | **missing** — see `run_emap_vit_late.sh` |
| ViT late fusion         | 2 | `configs/vit_late_fusion_fold_2.json`      | `checkpoints/vit_unet_late_fusion_fold_2_best_model.pth` |
| CNN intermediate fusion | — | `configs/unet.json`                        | `ckpts/IntermediateFusionUNet_best_model.pth` |
| CNN early+intermediate  | — | `configs/unet.json`                        | `ckpts/EarlyIntermediateFusionUNet_best_model.pth` |
| CNN late fusion         | — | `configs/early_fusion.json`                | `ckpts/Unet_best_model.pth` |

Two traps in that list:

- `ckpts_fold_late/ViTUNet_best_model.pth` is **not** a late-fusion checkpoint.
  It is a single-stream 2-channel `ViTUNet`, byte-identical to
  `ckpts_vit_nov15/early_ViTUNet_best_model_fold_1_ep13.pth`, i.e. early fusion
  fold 1. It is the checkpoint the older `run_emap_vit.sh` scores as "late
  fusion".
- ViT late fusion fold 1 was trained (slurm job 44142447, wandb run
  `n2gtjohk`, early-stopped at epoch 24 with val Dice 0.5544) but its `.pth` is
  gone. Re-run `sbatch train_ViT_late.sh` to regenerate it at
  `checkpoints/vit_unet_late_fusion_fold_1_best_model.pth`.

### Models where EMAP == Full is the expected answer

Two of the supported architectures are additive before the projection is
applied, so EMAP must reproduce the full model's metrics exactly. Those runs are
end-to-end checks on the harness rather than results:

- **Late fusion with `fusion_mode="avg"`** — `trainer.py` averages the two
  streams' logits, so `f(ct, pet) = (g(pet) + h(ct)) / 2`.
- **Mirror U-Net** — multimodal *fission*. In eval mode `forward` returns
  `D_P(E_P(x_P))`, a function of PET alone, so `f(ct, pet) = h(pet)`. The CT
  branch and the two shared heads are training-time regularizers and never
  reach the   returned logits; see `../../README_mirror_unet.md`.
  `run_mirror_readout.sh` check (2) is the cheap direct version of the same
  statement, and costs N rather than N² forwards.

## Current assumptions (in `evaluator.py`)

The architecture is detected from the checkpoint's parameter keys
(`EMAPEvaluator._detect_arch`), not from the file name or
`config["model"]["name"]` — `trainer.py` saves a bare `state_dict` under a name
that for late fusion is the submodel class (`ViTUNet`), not the wrapper.
Supported: `Unet`, `ViTUNet`, `IntermediateFusionUNet`,
`EarlyIntermediateFusionUNet`, `IntermediateFusionViTUNet`, `MirrorUNet`, and
`LateFusionUNet` over either backbone.

| Assumption                                                                             | Edit if your setup differs                                                                       |
| -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| Two-input models take `model(ct, pet)`; single-input models take one `[B, 2, H, W]` tensor as `[PET, CT]` | Add the class to `TWO_INPUT_MODELS`, or change `_forward`.                                      |
| Output `[B, 1, H, W]` binary logits, thresholded with `sigmoid > 0.5`                  | For multi-class: change the `1` in the buffer shapes to `C` and replace threshold with `argmax`. |
| Checkpoint is a bare `state_dict`, or wrapped under `"model_state_dict"`/`"state_dict"` | Extend `_extract_state_dict`.                                                                   |
| New architecture                                                                        | Add a prefix rule to `_detect_arch` and a build branch to `_init_model`.                        |
| `leaky_negative_slope` is left at the class default (0.0), **not** taken from the config | `trainer.py` never forwards it either, so the trained weights correspond to 0.0. Only change this if training starts forwarding it. |
| For `MirrorUNet`, the self-supervision args (`self_supervision`, `shuffle_patch`, `noise_sigma`), `shared_sees_clean_ct` and the three loss weights are left at their defaults | All of them are training-only: `transform_ct` fires on `self.training`, and eval-mode `forward` returns `seg_logits` alone. Forwarding them would change nothing. The auxiliary heads *do* carry parameters, so `use_bottleneck_decoder` / `use_classifier` are read off the checkpoint keys. |
| Dataset = `PETCTSliceDataset`, returns `(image[2,H,W], mask[1,H,W])`, augmentation off | Swap dataset class. **Augmentation must be disabled** — `f(a_i, b_j)` must be deterministic.     |

## Cost

`N²` forward passes per repeat. For the CNN models (including Mirror U-Net),
`N=500` -> ~10–30 min/repeat on one GPU. The ViT models are substantially slower
(ViT-base at 256², and both intermediate and late fusion run two encoders per
forward), so time a short `--n 100 --k 1` run before committing to `--n 500
--k 3`. Increase `--k` if EMAP dice varies across repeats.
