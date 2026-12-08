# MMI

MMI contains PET/CT segmentation models, dataset preparation utilities, model
training, and EMAP evaluation. Python implementation files live in `src/`;
`main.py` remains the training entry point, while model and dataset configs are
under `configs/`.

## Setup

Create and activate a Python environment, then install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Training logs to Weights & Biases. Log in with `wandb login`, or copy the
environment template and add your key:

```bash
cp .env.example .env
```

`train_and_emap.sh` automatically exports variables from `.env`. If you run
`main.py` directly, export `WANDB_API_KEY` in your shell first.

## Prepare data

For the NIfTI dataset, configure the input directories at the top of
`src/prepare_data.py`, then run:

```bash
python -m src.prepare_data
```

This creates the 2D cache in `data2d/` and its fold split file at
`data2d/splits_final.json`. PSMA configs use that generated split file. The
FDG/DICOM preparation utility is available with:

```bash
python -m src.prepare_data_fdg --help
```

## Train

Run a config from the repository root:

```bash
python main.py configs/mirror_unet_fold_0.json
```

## Train and evaluate with EMAP

By default, the helper trains the selected config, finds the checkpoint path
implied by that config, and then runs EMAP against it:

```bash
bash train_and_emap.sh configs/mirror_unet_fold_0.json 100 1
```

The optional positional values are the number of validation slices and
independent EMAP repeats; they default to `500` and `1`. To evaluate an
existing checkpoint without retraining, download a specific `.pth` file from
the linked `ckpts` folder and pass the local file path. The folder link itself
is not a checkpoint path:

```bash
bash train_and_emap.sh configs/mirror_unet_fold_0.json \
  --ckpt /path/to/ckpts/model_checkpoint.pth --n 100 --k 1
```

The script loads `.env` automatically for training; a supplied `--ckpt` skips
training. To run EMAP directly without the helper:

```bash
python -m src.emap.run \
  --config configs/mirror_unet_fold_0.json \
  --ckpt checkpoints/mirror_unet_v3_fold_0_best_model.pth \
  --n 100 --k 1
```

Fold-specific configs are kept separate because their data fold and run names
differ. Inactive device, input-shape, and logging/model options have been
removed rather than implying behavior the trainer does not implement. See
[the EMAP notes](src/emap/README.md) for evaluator assumptions and additional
experiment details.

## Project resources

[Pretrained Checkpoints](https://uofc-my.sharepoint.com/:f:/g/personal/ahmed_osman2_ucalgary_ca/IgA7Su3eXPD_RqXGnoFLz9z_AV4Bx8olA0tuwSJInyYF0I0?e=Tf1JX4)
