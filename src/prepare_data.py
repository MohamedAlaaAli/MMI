#!/usr/bin/env python3
"""Convert paired NIfTI PET/CT volumes into 2D slices and patient-level folds.

Configure ``images_dir``, ``labels_dir``, and ``out_dir`` below before running
``python -m src.prepare_data``. Saved image channels are ordered ``[PET, CT]``;
the module can be imported without starting conversion.
"""

import json
import os

import nibabel as nib
import numpy as np
from sklearn.model_selection import KFold
from tqdm import tqdm


# Input and output directories.
images_dir = "./data/imagesTr"
labels_dir = "./data/labelsTr"
out_dir = "./data2d"

save_empty_slices = False
n_splits = 3

CT_IDX = 0  # nnU-Net modality suffix _0000
PET_IDX = 1  # nnU-Net modality suffix _0001


def load_nifti(path):
    """Load a NIfTI image as a floating-point NumPy volume."""
    return nib.load(path).get_fdata()


def normalize_pet(pet):
    """Clip PET values to [0, 20] and scale them to [0, 1]."""
    pet = np.clip(pet, 0, 20)
    return pet / 20.0


def normalize_ct(ct):
    """Clip CT Hounsfield units to [-1000, 400] and scale to [0, 1]."""
    ct = np.clip(ct, -1000, 400)
    return (ct + 1000) / 1400.0


def get_case_ids(images_dir):
    """Return sorted case IDs inferred from ``<case>_<modality>.nii.gz`` files."""
    case_ids = set()
    for filename in os.listdir(images_dir):
        if filename.endswith(".nii.gz"):
            case_ids.add("_".join(filename.split("_")[:-1]))
    return sorted(case_ids)


def main():
    """Convert all matched volumes, then write the configured k-fold splits."""
    os.makedirs(out_dir, exist_ok=True)
    case_ids = get_case_ids(images_dir)
    case_to_slices = {}

    for case_id in tqdm(case_ids, desc="Processing cases"):
        ct_path = os.path.join(images_dir, f"{case_id}_{CT_IDX:04d}.nii.gz")
        pet_path = os.path.join(images_dir, f"{case_id}_{PET_IDX:04d}.nii.gz")
        label_path = os.path.join(labels_dir, f"{case_id}.nii.gz")

        if not (
            os.path.exists(ct_path)
            and os.path.exists(pet_path)
            and os.path.exists(label_path)
        ):
            print(f"Skipping {case_id} (missing files)")
            continue

        ct = load_nifti(ct_path)
        pet = load_nifti(pet_path)
        label = load_nifti(label_path)
        if not (ct.shape == pet.shape == label.shape):
            print(f"Shape mismatch in {case_id}, skipping")
            continue

        ct = normalize_ct(ct)
        pet = normalize_pet(pet)
        n_slices = ct.shape[2]

        case_out_dir = os.path.join(out_dir, case_id)
        os.makedirs(case_out_dir, exist_ok=True)
        slice_names = []

        for z in tqdm(range(n_slices), desc=case_id, leave=False):
            ct_slice = ct[:, :, z]
            pet_slice = pet[:, :, z]
            label_slice = label[:, :, z]

            if not save_empty_slices and np.sum(label_slice) == 0:
                continue

            image = np.stack([pet_slice, ct_slice], axis=0)
            slice_id = f"{case_id}_z{z:03d}"
            np.save(
                os.path.join(case_out_dir, f"{slice_id}_img.npy"),
                image.astype(np.float32),
            )
            np.save(
                os.path.join(case_out_dir, f"{slice_id}_mask.npy"),
                label_slice.astype(np.uint8),
            )
            slice_names.append(slice_id)

        case_to_slices[case_id] = slice_names

    print("Done slicing. Now creating splits...")
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    case_ids_array = np.array(case_ids)
    splits = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(case_ids_array)):
        train_slices = [
            slice_id
            for case_index in train_idx
            for slice_id in case_to_slices.get(case_ids_array[case_index], [])
        ]
        val_slices = [
            slice_id
            for case_index in val_idx
            for slice_id in case_to_slices.get(case_ids_array[case_index], [])
        ]
        splits.append({"train": train_slices, "val": val_slices})
        print(f"Fold {fold}: {len(train_slices)} train slices, {len(val_slices)} val slices")

    splits_path = os.path.join(out_dir, "splits_final.json")
    with open(splits_path, "w") as split_file:
        json.dump(splits, split_file, indent=4)
    print(f"Splits saved to {splits_path}")


if __name__ == "__main__":
    main()
