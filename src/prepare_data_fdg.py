#!/usr/bin/env python3
"""
prepare_data_fdg.py -- autoPET / FDG-PET-CT-Lesions (DICOM) -> 2D slice cache.

This is the DICOM counterpart of prepare_data.py (which slices the PSMA
nnU-Net-style NIfTI dataset). It emits exactly the layout
dataloaders.PETCTSliceDataset expects, so UNet early/late/intermediate fusion,
Mirror U-Net and the ViT fusion variants all train on it unchanged:

    <out_dir>/<case_id>/<case_id>_z<zzz>_img.npy    float32, (2, H, W), [PET, CT]
    <out_dir>/<case_id>/<case_id>_z<zzz>_mask.npy   uint8,   (H, W),    {0, 1}
    <out_dir>/<case_id>/case_meta.json              per-case provenance + slice list
    <out_dir>/splits_final_fdg.json                 slice-level k-fold splits
    <out_dir>/fdg_metadata.csv                      one row per converted study

Source layout (TCIA FDG-PET-CT-Lesions, 1014 studies / 900 patients):

    <dicom_root>/PETCT_<hash>/<study_uid>/CT_<uid>/*.dcm    e.g. 512x512, HU
                                         /PT_<uid>/*.dcm    e.g. 400x400, Bq/mL
                                         /SEG_<uid>/*.dcm   multi-frame binary SEG

Per study:
  1. The PT series is read slice by slice and rescaled per slice. This matters:
     in this collection RescaleSlope is *different for every PET slice*, so the
     usual "read the volume, apply one slope" shortcut silently corrupts the
     intensities. Bq/mL is then converted to body-weight SUV.
  2. The CT series is read (HU) and resampled onto the PT grid with linear
     interpolation and air (-1000 HU) padding, i.e. autoPET's "CTres".
  3. The DICOM SEG is decoded into a binary lesion mask on the PT grid by
     matching each frame's ImagePositionPatient to a PT slice (robust to
     reversed/sparse frame order and to multi-segment objects).
  4. Both channels are normalised with the same windows prepare_data.py uses
     (SUV [0, 20] -> [0, 1]; HU [-1000, 400] -> [0, 1]) and written as 2D
     slices in the same index convention as the NIfTI pipeline.

Typical use:

    # convert (resumable; safe to re-run, finished cases are skipped)
    python prepare_data_fdg.py --workers 8

    # one SLURM array task per shard, then the splits once at the end
    python prepare_data_fdg.py --stage convert --shard 3/16 --workers 8
    python prepare_data_fdg.py --stage splits

Run `--stage scan --qc 3` first for a quick dry run on three studies.
"""

import argparse
import csv
import glob
import json
import os
import sys
import traceback
from collections import Counter
from datetime import datetime, timedelta
from multiprocessing import Pool

import numpy as np
import pydicom
import SimpleITK as sitk
from sklearn.model_selection import KFold
from tqdm import tqdm

# ======================
# DEFAULTS
# ======================
DEFAULT_DICOM_ROOT = "/work/boursalie_lab/ahmed.osman2/MMI_DATASETS/fdg_dicom/fdg_pet_ct_lesions"
DEFAULT_OUT_DIR = "/work/boursalie_lab/ahmed.osman2/MMI_DATASETS/fdg_2d"

CASE_PREFIX = "fdg"          # case ids look like fdg_<tcia_hash>_<study_date>
SPLITS_NAME = "splits_final_fdg.json"
META_NAME = "case_meta.json"
METADATA_CSV = "fdg_metadata.csv"
MANIFEST_NAME = "manifest.json"

PET_SUV_CLIP = 20.0          # same windows as prepare_data.py
CT_HU_MIN, CT_HU_MAX = -1000.0, 400.0
CT_PAD_HU = -1000.0          # air outside the CT field of view
SUV_MAX_SANE = 5000.0        # above this the SUV conversion itself is wrong
SUV_MAX_EXPECTED = 300.0     # above this is flagged for QC (bladder/injection site)
SUSPECT_LESION_SUV = 2.0     # an annotated lesion never peaks below this


class CaseError(Exception):
    """A study that cannot be converted (bad geometry, missing tags, ...)."""


# ======================
# DICOM GEOMETRY / IO
# ======================
def _as_float_array(value):
    """Convert DICOM multi-value coordinates to a float64 NumPy array."""
    return np.asarray([float(v) for v in value], dtype=np.float64)


def _series_axes(ds):
    """x/y/z index directions of a DICOM slice, in patient coordinates."""
    iop = _as_float_array(ds.ImageOrientationPatient)
    x_dir, y_dir = iop[:3], iop[3:6]
    z_dir = np.cross(x_dir, y_dir)
    norm = np.linalg.norm(z_dir)
    if norm < 1e-6:
        raise CaseError("degenerate ImageOrientationPatient")
    return x_dir, y_dir, z_dir / norm


def read_dicom_series(series_dir):
    """
    Read one single-frame DICOM series into (volume, geom).

    volume: float32 (nz, ny, nx), rescaled per slice (HU for CT, Bq/mL for PT)
    geom:   dict with the SimpleITK origin/spacing/direction of that volume plus
            the per-slice headers needed for SUV conversion and SEG matching.
    """
    paths = sorted(glob.glob(os.path.join(series_dir, "*.dcm")))
    if not paths:
        raise CaseError(f"no DICOM files in {series_dir}")

    headers = []
    for path in paths:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
        if not hasattr(ds, "ImagePositionPatient") or not hasattr(ds, "ImageOrientationPatient"):
            continue
        headers.append((path, ds))
    if not headers:
        raise CaseError(f"no localisable slices in {series_dir}")

    x_dir, y_dir, z_dir = _series_axes(headers[0][1])

    # Sort along the slice normal rather than by InstanceNumber: a few TCIA
    # series number their instances backwards.
    located = []
    for path, ds in headers:
        loc = float(np.dot(_as_float_array(ds.ImagePositionPatient), z_dir))
        located.append((loc, path, ds))
    located.sort(key=lambda t: t[0])

    # Drop duplicated slice locations (repeated instances do occur in TCIA).
    kept, seen = [], set()
    for loc, path, ds in located:
        key = round(loc, 3)
        if key in seen:
            continue
        seen.add(key)
        kept.append((loc, path, ds))

    nz = len(kept)
    rows, cols = int(kept[0][2].Rows), int(kept[0][2].Columns)

    volume = np.empty((nz, rows, cols), dtype=np.float32)
    for i, (_loc, path, _ds) in enumerate(kept):
        ds_full = pydicom.dcmread(path)
        if int(ds_full.Rows) != rows or int(ds_full.Columns) != cols:
            raise CaseError(f"in-plane size changes inside {series_dir}")
        slope = float(getattr(ds_full, "RescaleSlope", 1.0))
        intercept = float(getattr(ds_full, "RescaleIntercept", 0.0))
        volume[i] = ds_full.pixel_array.astype(np.float32) * slope + intercept

    # PixelSpacing is [between-rows (y), between-columns (x)].
    pix = _as_float_array(kept[0][2].PixelSpacing)
    dy, dx = float(pix[0]), float(pix[1])
    if nz > 1:
        dz = float(np.median(np.diff([loc for loc, _, _ in kept])))
    else:
        dz = float(getattr(kept[0][2], "SliceThickness", 1.0) or 1.0)
    if dz <= 0:
        raise CaseError("non-positive slice spacing")

    origin = _as_float_array(kept[0][2].ImagePositionPatient)
    direction = (
        x_dir[0], y_dir[0], z_dir[0],
        x_dir[1], y_dir[1], z_dir[1],
        x_dir[2], y_dir[2], z_dir[2],
    )

    geom = {
        "origin": tuple(float(v) for v in origin),
        "spacing": (dx, dy, dz),
        "direction": tuple(float(v) for v in direction),
        "z_dir": z_dir,
        "origin_loc": kept[0][0],
        "shape": (nz, rows, cols),
        "reference_header": kept[0][2],
        "n_files": len(paths),
    }
    return volume, geom


def to_sitk(volume, geom):
    """Wrap a z-y-x NumPy volume in a SimpleITK image with its DICOM geometry."""
    img = sitk.GetImageFromArray(volume)
    img.SetOrigin(geom["origin"])
    img.SetSpacing(geom["spacing"])
    img.SetDirection(geom["direction"])
    return img


# ======================
# SUV
# ======================
def _tag_str(ds, name, default=""):
    """DICOM tags can be absent, empty or present-but-None; normalise to a string."""
    value = getattr(ds, name, None)
    if value is None:
        return default
    value = str(value).strip()
    return value or default


def _dicom_datetime(date_str, time_str):
    """Parse DICOM date and time strings, returning ``None`` if either is invalid."""
    date_str = str(date_str).strip()
    time_str = str(time_str).strip()
    if not date_str or not time_str:
        return None
    if "." in time_str:
        time_str = time_str.split(".")[0]
    time_str = (time_str + "000000")[:6]
    try:
        return datetime.strptime(date_str[:8] + time_str, "%Y%m%d%H%M%S")
    except ValueError:
        return None


def _scan_datetime(ds, suv_ref):
    """Reference time the PET was decay-corrected to."""
    study_date = _tag_str(ds, "StudyDate")
    series_dt = _dicom_datetime(_tag_str(ds, "SeriesDate", study_date), _tag_str(ds, "SeriesTime"))
    acq_dt = _dicom_datetime(
        _tag_str(ds, "AcquisitionDate", study_date), _tag_str(ds, "AcquisitionTime")
    )
    if suv_ref == "acquisition":
        return acq_dt or series_dt, "acquisition" if acq_dt else "series"
    return series_dt or acq_dt, "series" if series_dt else "acquisition"


def suv_bodyweight_factor(ds, suv_ref="series", default_weight=None):
    """
    Multiplicative factor turning Bq/mL into body-weight SUV:

        SUV_bw = c[Bq/mL] * weight[g] / dose_at_scan_start[Bq]

    Returns (factor, info-dict). The PET series in this collection are
    DECY-corrected to the series start (DecayCorrection == START), so the dose
    is decayed from injection to the scan reference time.
    """
    units = _tag_str(ds, "Units").upper()
    info = {"pet_units": units, "suv_ref": suv_ref}

    if units in ("GML", "CNTS/GML"):
        info["suv_mode"] = "already_suv"
        return 1.0, info
    if units != "BQML":
        raise CaseError(f"unsupported PET Units={units!r}")

    seq = getattr(ds, "RadiopharmaceuticalInformationSequence", None)
    if not seq:
        raise CaseError("missing RadiopharmaceuticalInformationSequence")
    rp = seq[0]

    try:
        total_dose = float(rp.RadionuclideTotalDose)       # Bq
        half_life = float(rp.RadionuclideHalfLife)         # s
    except (AttributeError, TypeError, ValueError):
        raise CaseError("missing RadionuclideTotalDose / RadionuclideHalfLife")
    if total_dose <= 0 or half_life <= 0:
        raise CaseError("non-positive dose or half-life")

    weight = getattr(ds, "PatientWeight", None)
    weight = float(weight) if weight not in (None, "") else 0.0
    if weight <= 0:
        if default_weight is None:
            raise CaseError("missing PatientWeight (use --default-weight to override)")
        weight = float(default_weight)
        info["weight_source"] = "default"
    else:
        info["weight_source"] = "dicom"
    info["patient_weight_kg"] = weight

    # Prefer the full injection datetime; fall back to the scan date plus the
    # injection time of day (and let the caller's cross-midnight fix handle the
    # case where the injection was on the previous calendar day).
    start_raw = _tag_str(rp, "RadiopharmaceuticalStartDateTime")
    if len(start_raw) >= 14:
        start_dt = _dicom_datetime(start_raw[:8], start_raw[8:])
    else:
        start_dt = _dicom_datetime(
            _tag_str(ds, "SeriesDate", _tag_str(ds, "StudyDate")),
            _tag_str(rp, "RadiopharmaceuticalStartTime"),
        )
    if start_dt is None:
        raise CaseError("unparsable RadiopharmaceuticalStartTime")

    scan_dt, ref_used = _scan_datetime(ds, suv_ref)
    if scan_dt is None:
        raise CaseError("unparsable scan reference time")

    delay_s = (scan_dt - start_dt).total_seconds()
    if delay_s < 0:  # injection before midnight, scan after
        delay_s = (scan_dt + timedelta(days=1) - start_dt).total_seconds()
    if delay_s < 0 or delay_s > 6 * 3600:
        raise CaseError(f"implausible injection-to-scan delay: {delay_s:.0f}s")

    decayed_dose = total_dose * 0.5 ** (delay_s / half_life)
    factor = 1000.0 * weight / decayed_dose

    info.update(
        suv_mode="bodyweight",
        suv_ref_used=ref_used,
        injected_dose_bq=total_dose,
        half_life_s=half_life,
        delay_s=delay_s,
        decayed_dose_bq=decayed_dose,
        suv_factor=factor,
        radiopharmaceutical=_tag_str(rp, "Radiopharmaceutical"),
    )
    return factor, info


# ======================
# SEG
# ======================
def _fg_item(frame_fg, shared_fg, seq_name):
    """A functional-group item, taken per frame when present, else from the shared group."""
    for group in (frame_fg, shared_fg):
        if group is None:
            continue
        seq = getattr(group, seq_name, None)
        if seq:
            return seq[0]
    return None


_INPLANE_NAMES = {
    (1, 0, 0, 1): "identity",
    (1, 0, 0, -1): "flip_y",
    (-1, 0, 0, 1): "flip_x",
    (-1, 0, 0, -1): "rot180",
    (0, 1, 1, 0): "transpose",
}


def read_seg_mask(seg_path, pet_geom, pet_img):
    """
    Decode a binary DICOM SEG onto the PET grid -> uint8 (nz, ny, nx).

    Each frame is placed through *its own* geometry rather than by frame order:
    position, orientation and pixel spacing are mapped into PET index space, so
    a SEG stored flipped or offset relative to its PET lands correctly. That is
    not hypothetical here -- 342 of the 1014 studies in this collection store
    the segmentation with ImageOrientationPatient [1,0,0, 0,-1,0], i.e. mirrored
    in y against the PET it references. Matching on the z position alone puts
    those lesions in mid-air.
    """
    ds = pydicom.dcmread(seg_path)
    nz, ny, nx = pet_geom["shape"]
    mask = np.zeros((nz, ny, nx), dtype=np.uint8)
    info = {"seg_frames": 0, "seg_frames_with_lesion": 0, "seg_frames_mapped": 0}

    if not hasattr(ds, "PixelData"):
        info["seg_note"] = "no PixelData (treated as lesion-free)"
        return mask, info

    frames = ds.pixel_array
    if frames.ndim == 2:
        frames = frames[None]
    frames = (frames > 0).astype(np.uint8)
    info["seg_frames"] = int(frames.shape[0])

    lesion_frames = [i for i in range(frames.shape[0]) if frames[i].any()]
    info["seg_frames_with_lesion"] = len(lesion_frames)
    if not lesion_frames:
        return mask, info

    shared_seq = getattr(ds, "SharedFunctionalGroupsSequence", None)
    shared = shared_seq[0] if shared_seq else None
    pffg = getattr(ds, "PerFrameFunctionalGroupsSequence", None)

    if pffg is None or len(pffg) != frames.shape[0]:
        # Without per-frame geometry the only defensible reading is frame order,
        # and only when the SEG and the PET agree on shape.
        if frames.shape == (nz, ny, nx):
            np.maximum(mask, frames, out=mask)
            info["seg_frames_mapped"] = len(lesion_frames)
            info["seg_note"] = "matched by frame order (no per-frame geometry)"
            return mask, info
        raise CaseError(
            f"SEG is {frames.shape} against a PET of {(nz, ny, nx)} and has no per-frame geometry"
        )

    def to_index(point):
        return np.asarray(
            pet_img.TransformPhysicalPointToContinuousIndex(tuple(float(v) for v in point)),
            dtype=np.float64,
        )

    transforms = set()
    for i in lesion_frames:
        frame_fg = pffg[i]
        plane_pos = _fg_item(frame_fg, shared, "PlanePositionSequence")
        plane_orient = _fg_item(frame_fg, shared, "PlaneOrientationSequence")
        measures = _fg_item(frame_fg, shared, "PixelMeasuresSequence")
        if plane_pos is None or plane_orient is None or measures is None:
            raise CaseError("SEG frame is missing its position, orientation or pixel spacing")

        position = _as_float_array(plane_pos.ImagePositionPatient)
        iop = _as_float_array(plane_orient.ImageOrientationPatient)
        spacing = _as_float_array(measures.PixelSpacing)  # [between rows (y), between columns (x)]
        x_dir, y_dir = iop[:3], iop[3:6]

        origin_idx = to_index(position)
        col_step = to_index(position + spacing[1] * x_dir) - origin_idx
        row_step = to_index(position + spacing[0] * y_dir) - origin_idx

        k = int(round(origin_idx[2]))
        if not 0 <= k < nz or abs(origin_idx[2] - k) > 0.5:
            continue  # frame sits outside the PET volume

        lattice = np.concatenate([col_step, row_step, origin_idx[:2]])
        if np.max(np.abs(lattice - np.round(lattice))) > 0.05:
            raise CaseError("SEG frame does not sit on the PET voxel lattice")
        if max(abs(col_step[2]), abs(row_step[2])) > 0.05:
            raise CaseError("SEG frame plane is oblique to the PET slices")

        rows_idx, cols_idx = np.nonzero(frames[i])
        xs = np.round(origin_idx[0] + rows_idx * row_step[0] + cols_idx * col_step[0]).astype(np.int64)
        ys = np.round(origin_idx[1] + rows_idx * row_step[1] + cols_idx * col_step[1]).astype(np.int64)
        keep = (xs >= 0) & (xs < nx) & (ys >= 0) & (ys < ny)
        mask[k, ys[keep], xs[keep]] = 1

        info["seg_frames_mapped"] += 1
        transforms.add(
            (int(round(col_step[0])), int(round(col_step[1])),
             int(round(row_step[0])), int(round(row_step[1])))
        )

    if info["seg_frames_mapped"] == 0:
        raise CaseError("no SEG frame could be mapped onto the PET grid")

    info["seg_inplane_transform"] = "+".join(
        sorted(_INPLANE_NAMES.get(t, str(t)) for t in transforms)
    )
    return mask, info


# ======================
# NORMALISATION (identical windows to prepare_data.py)
# ======================
def normalize_pet(pet, clip=PET_SUV_CLIP):
    """Clip SUV values at ``clip`` and scale them to [0, 1]."""
    return np.clip(pet, 0.0, clip) / clip


def normalize_ct(ct, hu_min=CT_HU_MIN, hu_max=CT_HU_MAX):
    """Clip CT values to the configured HU window and scale them to [0, 1]."""
    return (np.clip(ct, hu_min, hu_max) - hu_min) / (hu_max - hu_min)


# ======================
# STUDY DISCOVERY
# ======================
def _pick_series(study_dir, prefix):
    """Return sorted paths for study series whose directory starts with prefix."""
    hits = sorted(d for d in os.listdir(study_dir) if d.startswith(prefix + "_"))
    return [os.path.join(study_dir, h) for h in hits]


def scan_studies(dicom_root):
    """Walk the collection once and return one record per study."""
    studies = []
    patients = sorted(
        p for p in os.listdir(dicom_root) if os.path.isdir(os.path.join(dicom_root, p))
    )
    for patient in tqdm(patients, desc="Scanning patients"):
        patient_dir = os.path.join(dicom_root, patient)
        for study_uid in sorted(os.listdir(patient_dir)):
            study_dir = os.path.join(patient_dir, study_uid)
            if not os.path.isdir(study_dir):
                continue
            ct_dirs, pt_dirs, seg_dirs = (
                _pick_series(study_dir, "CT"),
                _pick_series(study_dir, "PT"),
                _pick_series(study_dir, "SEG"),
            )
            record = {
                "patient_id": patient,
                "study_uid": study_uid,
                "study_dir": study_dir,
                "ct_dir": ct_dirs[0] if ct_dirs else None,
                "pt_dir": pt_dirs[0] if pt_dirs else None,
                "seg_dir": seg_dirs[0] if seg_dirs else None,
                "n_series": {"CT": len(ct_dirs), "PT": len(pt_dirs), "SEG": len(seg_dirs)},
            }
            studies.append(record)
    return studies


def load_or_build_manifest(dicom_root, manifest_path, rebuild=False):
    """Load a cached study manifest or scan the DICOM tree and write one."""
    if os.path.exists(manifest_path) and not rebuild:
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
        print(f"Manifest: {len(manifest['studies'])} studies (cached at {manifest_path})")
        return manifest["studies"]

    studies = scan_studies(dicom_root)
    os.makedirs(os.path.dirname(manifest_path) or ".", exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump({"dicom_root": dicom_root, "studies": studies}, f, indent=2)
    print(f"Manifest: {len(studies)} studies -> {manifest_path}")
    return studies


def case_id_for(record, study_date):
    """fdg_<tcia_hash>_<YYYY-MM-DD>, mirroring the psma_<hash>_<date> case ids.

    Underscores only ever separate the prefix, the hash and the date, so
    dataloaders.PETCTSliceDataset recovers the case from "<case>_z<zzz>".
    """
    tag = record["patient_id"]
    if tag.upper().startswith("PETCT_"):
        tag = tag.split("_", 1)[1]
    date = study_date if study_date else "unknown"
    return f"{CASE_PREFIX}_{tag}_{date}"


# ======================
# PER-STUDY CONVERSION
# ======================
def convert_case(record, cfg):
    """
    Convert one study and write its slices. Returns the case_meta dict.

    Safe to call repeatedly: a case whose meta says "ok" is skipped unless
    cfg["overwrite"] is set.
    """
    if not record["pt_dir"] or not record["ct_dir"]:
        return {
            "status": "failed",
            "patient_id": record["patient_id"],
            "study_uid": record["study_uid"],
            "error": "missing CT or PT series",
        }

    # The study date is only needed for the case id, so read one cheap header.
    pt_files = sorted(glob.glob(os.path.join(record["pt_dir"], "*.dcm")))
    if not pt_files:
        return {
            "status": "failed",
            "patient_id": record["patient_id"],
            "study_uid": record["study_uid"],
            "error": "empty PT series",
        }
    head = pydicom.dcmread(pt_files[0], stop_before_pixels=True)
    raw_date = str(getattr(head, "StudyDate", "") or getattr(head, "SeriesDate", ""))
    study_date = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}" if len(raw_date) >= 8 else ""
    case_id = case_id_for(record, study_date)

    case_dir = os.path.join(cfg["out_dir"], case_id)
    meta_path = os.path.join(case_dir, META_NAME)
    if os.path.exists(meta_path) and not cfg["overwrite"]:
        try:
            with open(meta_path, "r") as f:
                meta = json.load(f)
            if meta.get("status") == "ok":
                meta["skipped"] = True
                return meta
        except (OSError, json.JSONDecodeError):
            pass

    meta = {
        "case_id": case_id,
        "patient_id": record["patient_id"],
        "study_uid": record["study_uid"],
        "study_date": study_date,
        "status": "failed",
        "slice_ids": [],
    }

    try:
        # ---- PET -> SUV -------------------------------------------------
        pet, pet_geom = read_dicom_series(record["pt_dir"])
        factor, suv_info = suv_bodyweight_factor(
            pet_geom["reference_header"],
            suv_ref=cfg["suv_ref"],
            default_weight=cfg["default_weight"],
        )
        pet *= np.float32(factor)
        pet_max = float(pet.max())
        if not np.isfinite(pet_max) or pet_max > SUV_MAX_SANE:
            raise CaseError(f"implausible SUV range (max {pet_max:.1f})")
        meta.update(suv_info)
        meta["pet_suv_max"] = pet_max
        if pet_max > SUV_MAX_EXPECTED:
            meta["suv_warning"] = f"max SUV {pet_max:.0f} is high -- check the conversion" 
        meta["pet_shape"] = list(pet_geom["shape"])
        meta["pet_spacing"] = list(pet_geom["spacing"])

        # ---- CT -> PET grid ("CTres") ----------------------------------
        pet_img = to_sitk(pet, pet_geom)
        ct, ct_geom = read_dicom_series(record["ct_dir"])
        ct_res = sitk.Resample(
            to_sitk(ct, ct_geom),
            pet_img,
            sitk.Transform(),
            sitk.sitkLinear,
            CT_PAD_HU,
            sitk.sitkFloat32,
        )
        ct = sitk.GetArrayFromImage(ct_res).astype(np.float32)
        meta["ct_shape_native"] = list(ct_geom["shape"])
        meta["ct_spacing_native"] = list(ct_geom["spacing"])

        # ---- SEG -> lesion mask ----------------------------------------
        if record["seg_dir"]:
            seg_files = sorted(glob.glob(os.path.join(record["seg_dir"], "*.dcm")))
            if len(seg_files) != 1:
                meta["seg_note"] = f"{len(seg_files)} SEG files, using the first"
            if not seg_files:
                raise CaseError("SEG directory is empty")
            mask, seg_info = read_seg_mask(seg_files[0], pet_geom, pet_img)
            meta.update(seg_info)
        else:
            mask = np.zeros(pet_geom["shape"], dtype=np.uint8)
            meta["seg_note"] = "no SEG series (treated as lesion-free)"

        lesion_voxels = int(mask.sum())
        meta["lesion_voxels"] = lesion_voxels
        meta["is_positive"] = lesion_voxels > 0

        # Guard against a mask that decodes "successfully" but lands on the
        # wrong tissue: an annotated FDG lesion is avid by construction, so a
        # mask whose brightest voxel is background-dark means the geometry is
        # wrong, not that the lesion is cold.
        if lesion_voxels:
            lesion_suv = pet[mask > 0]
            meta["lesion_suv_mean"] = float(lesion_suv.mean())
            meta["lesion_suv_p90"] = float(np.percentile(lesion_suv, 90))
            meta["lesion_suv_max"] = float(lesion_suv.max())
            meta["suspect_mask"] = bool(meta["lesion_suv_max"] < SUSPECT_LESION_SUV)

        # ---- normalise + slice -----------------------------------------
        # (x, y, z) index order, i.e. the same convention as
        # nib.load(...).get_fdata() in prepare_data.py.
        pet = np.transpose(normalize_pet(pet, cfg["pet_clip"]), (2, 1, 0))
        ct = np.transpose(normalize_ct(ct, cfg["ct_hu_min"], cfg["ct_hu_max"]), (2, 1, 0))
        mask = np.transpose(mask, (2, 1, 0))
        n_z = pet.shape[2]

        os.makedirs(case_dir, exist_ok=True)
        # A re-conversion can keep a different set of z indices, so clear the
        # previous run's slices instead of leaving orphans behind.
        for stale in glob.glob(os.path.join(case_dir, f"{case_id}_z*.npy")):
            os.remove(stale)

        slice_ids, kept_positive, kept_empty = [], 0, 0
        for z in range(n_z):
            mask_slice = mask[:, :, z]
            positive = bool(mask_slice.any())
            if not positive:
                if not cfg["save_empty_slices"]:
                    continue
                if cfg["empty_slice_stride"] > 1 and (z % cfg["empty_slice_stride"]) != 0:
                    continue

            image = np.stack([pet[:, :, z], ct[:, :, z]], axis=0)
            slice_id = f"{case_id}_z{z:03d}"
            np.save(os.path.join(case_dir, f"{slice_id}_img.npy"), image.astype(cfg["dtype"]))
            np.save(os.path.join(case_dir, f"{slice_id}_mask.npy"), mask_slice.astype(np.uint8))
            slice_ids.append(slice_id)
            kept_positive += int(positive)
            kept_empty += int(not positive)

        meta.update(
            status="ok",
            n_slices_volume=n_z,
            n_slices_saved=len(slice_ids),
            n_slices_positive=kept_positive,
            n_slices_empty=kept_empty,
            slice_ids=slice_ids,
            dtype=cfg["dtype"],
            pet_clip=cfg["pet_clip"],
            ct_window=[cfg["ct_hu_min"], cfg["ct_hu_max"]],
        )
    except CaseError as exc:
        meta["error"] = str(exc)
    except Exception as exc:  # noqa: BLE001 - one bad study must not kill the run
        meta["error"] = f"{type(exc).__name__}: {exc}"
        meta["traceback"] = traceback.format_exc(limit=5)

    os.makedirs(case_dir, exist_ok=True)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def _worker(args):
    """Convert a ``(study_record, config)`` pair for multiprocessing."""
    record, cfg = args
    try:
        return convert_case(record, cfg)
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "failed",
            "patient_id": record.get("patient_id"),
            "study_uid": record.get("study_uid"),
            "error": f"worker crashed: {type(exc).__name__}: {exc}",
        }


# ======================
# SPLITS
# ======================
def collect_metas(out_dir):
    """Read per-case metadata JSON files, reporting but skipping unreadable files."""
    metas = []
    for meta_path in sorted(glob.glob(os.path.join(out_dir, "*", META_NAME))):
        try:
            with open(meta_path, "r") as f:
                metas.append(json.load(f))
        except (OSError, json.JSONDecodeError):
            print(f"  ! unreadable {meta_path}")
    return metas


def build_splits(out_dir, n_splits=3, seed=42, level="patient", splits_name=SPLITS_NAME,
                 drop_suspect=False):
    """
    Slice-level k-fold splits in the format dataloaders.get_dataloaders reads:
    [{"train": [slice_id, ...], "val": [...]}, ...].

    Folds are grouped by `level`. The default, "patient", keeps every study of a
    patient on the same side of the split -- 1014 studies come from 900
    patients here, so splitting per study would leak follow-up scans of the
    same patient into validation.
    """
    metas = [m for m in collect_metas(out_dir) if m.get("status") == "ok"]
    usable = [m for m in metas if m.get("slice_ids")]

    # Studies whose mask never reaches SUV SUSPECT_LESION_SUV annotate tissue
    # that is not FDG-avid -- in this collection that means the PET voxels under
    # the mask were zeroed by de-identification, so the slices would teach the
    # model to segment air.
    suspect = [m for m in usable if m.get("suspect_mask")]
    if suspect:
        print(
            f"{len(suspect)} studies have a mask that never exceeds SUV {SUSPECT_LESION_SUV}"
            + (" -- excluded" if drop_suspect else " -- KEPT (pass --drop-suspect to exclude)")
        )
        for m in suspect[:10]:
            print(f"    {m['case_id']}: peak SUV in mask {m.get('lesion_suv_max', float('nan')):.2f}")
        if drop_suspect:
            usable = [m for m in usable if not m.get("suspect_mask")]
    if not usable:
        raise SystemExit(f"No converted cases with slices under {out_dir} -- run --stage convert first.")

    groups = {}
    for meta in usable:
        key = meta["patient_id"] if level == "patient" else meta["case_id"]
        groups.setdefault(key, []).append(meta)

    keys = np.array(sorted(groups))
    n_splits = min(n_splits, len(keys))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    splits, fold_stats = [], []
    for fold, (train_idx, val_idx) in enumerate(kf.split(keys)):
        fold_entry, stats = {}, {"fold": fold}
        for name, idx in (("train", train_idx), ("val", val_idx)):
            metas_in = [m for k in keys[idx] for m in groups[k]]
            fold_entry[name] = [s for m in metas_in for s in m["slice_ids"]]
            stats[f"n_{name}_slices"] = len(fold_entry[name])
            stats[f"n_{name}_cases"] = len(metas_in)
            stats[f"n_{name}_{level}s"] = len(idx)
        splits.append(fold_entry)
        fold_stats.append(stats)
        print(
            f"Fold {fold}: {stats['n_train_slices']} train / {stats['n_val_slices']} val slices "
            f"({stats['n_train_cases']} / {stats['n_val_cases']} studies)"
        )

    splits_path = os.path.join(out_dir, splits_name)
    with open(splits_path, "w") as f:
        json.dump(splits, f, indent=4)
    print(f"Splits -> {splits_path}")

    summary = {
        "out_dir": os.path.abspath(out_dir),
        "splits_file": os.path.abspath(splits_path),
        "n_splits": n_splits,
        "split_level": level,
        "seed": seed,
        "n_cases_ok": len(metas),
        "n_cases_with_slices": len(usable),
        "n_patients": len({m["patient_id"] for m in usable}),
        "n_slices": sum(len(m["slice_ids"]) for m in usable),
        "n_slices_positive": sum(m.get("n_slices_positive", 0) for m in usable),
        "n_suspect_masks": len(suspect),
        "suspect_masks_dropped": bool(drop_suspect and suspect),
        "suspect_cases": [m["case_id"] for m in suspect],
        "seg_inplane_transforms": dict(
            Counter(m.get("seg_inplane_transform") for m in metas if m.get("seg_inplane_transform"))
        ),
        "folds": fold_stats,
    }
    with open(os.path.join(out_dir, "dataset_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    write_metadata_csv(out_dir, metas)
    return splits_path, summary


def write_metadata_csv(out_dir, metas):
    """Write selected per-study conversion and QC fields to the metadata CSV."""
    fields = [
        "case_id", "patient_id", "study_date", "status", "pet_units", "suv_mode",
        "suv_ref_used", "patient_weight_kg", "weight_source", "injected_dose_bq",
        "delay_s", "suv_factor", "pet_suv_max", "lesion_voxels", "is_positive",
        "lesion_suv_mean", "lesion_suv_p90", "lesion_suv_max", "suspect_mask",
        "n_slices_volume", "n_slices_saved", "n_slices_positive", "n_slices_empty",
        "seg_frames", "seg_frames_with_lesion", "seg_frames_mapped",
        "seg_inplane_transform", "error",
    ]
    path = os.path.join(out_dir, METADATA_CSV)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for meta in sorted(metas, key=lambda m: m.get("case_id") or ""):
            writer.writerow(meta)
    print(f"Per-study metadata -> {path}")


# ======================
# CLI
# ======================
def parse_args(argv=None):
    """Build and parse the FDG preparation command-line arguments."""
    p = argparse.ArgumentParser(
        description="Convert the autoPET FDG PET/CT DICOM collection into the ./data2d slice format.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dicom-root", default=DEFAULT_DICOM_ROOT, help="collection root (PETCT_* dirs)")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="where the 2D slice cache is written")
    p.add_argument("--stage", default="all", choices=["all", "scan", "convert", "splits"])
    p.add_argument("--workers", type=int, default=1, help="processes used for conversion")
    p.add_argument("--shard", default=None, metavar="K/N",
                   help="convert only shard K of N (for SLURM array jobs)")
    p.add_argument("--limit", type=int, default=None, help="convert at most this many studies")
    p.add_argument("--qc", type=int, default=None,
                   help="convert only N studies, print per-study stats, and skip the splits step")
    p.add_argument("--overwrite", action="store_true", help="redo cases that already finished")
    p.add_argument("--rebuild-manifest", action="store_true", help="re-walk the collection")
    p.add_argument("--save-empty-slices", action="store_true",
                   help="also keep lesion-free slices (prepare_data.py drops them)")
    p.add_argument("--empty-slice-stride", type=int, default=1,
                   help="with --save-empty-slices, keep every Nth lesion-free slice")
    p.add_argument("--dtype", default="float32", choices=["float32", "float16"],
                   help="image dtype on disk (masks are always uint8)")
    p.add_argument("--suv-ref", default="series", choices=["series", "acquisition"],
                   help="decay-correction reference time for SUV")
    p.add_argument("--default-weight", type=float, default=None,
                   help="fallback PatientWeight in kg; without it such studies fail")
    p.add_argument("--pet-clip", type=float, default=PET_SUV_CLIP, help="SUV clip for normalisation")
    p.add_argument("--ct-hu-min", type=float, default=CT_HU_MIN)
    p.add_argument("--ct-hu-max", type=float, default=CT_HU_MAX)
    p.add_argument("--n-splits", type=int, default=3)
    p.add_argument("--split-level", default="patient", choices=["patient", "study"],
                   help="group folds by patient (no follow-up leakage) or by study")
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--drop-suspect", action="store_true",
                   help="leave studies whose lesion mask never exceeds SUV "
                        f"{SUSPECT_LESION_SUV} out of the splits")
    return p.parse_args(argv)


def main(argv=None):
    """Run the requested manifest scan, conversion, QC, and/or split stage."""
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    cfg = {
        "out_dir": args.out_dir,
        "overwrite": args.overwrite,
        "save_empty_slices": args.save_empty_slices,
        "empty_slice_stride": max(1, args.empty_slice_stride),
        "dtype": args.dtype,
        "suv_ref": args.suv_ref,
        "default_weight": args.default_weight,
        "pet_clip": args.pet_clip,
        "ct_hu_min": args.ct_hu_min,
        "ct_hu_max": args.ct_hu_max,
    }

    if args.stage == "splits":
        build_splits(args.out_dir, args.n_splits, args.split_seed, args.split_level,
                     drop_suspect=args.drop_suspect)
        return 0

    studies = load_or_build_manifest(
        args.dicom_root,
        os.path.join(args.out_dir, MANIFEST_NAME),
        rebuild=args.rebuild_manifest,
    )
    if args.stage == "scan" and args.qc is None:
        return 0

    if args.shard:
        k, n = (int(v) for v in args.shard.split("/"))
        if not 0 <= k < n:
            raise SystemExit(f"--shard {args.shard}: need 0 <= K < N")
        studies = [s for i, s in enumerate(studies) if i % n == k]
        print(f"Shard {k}/{n}: {len(studies)} studies")

    if args.qc is not None:
        studies = studies[: args.qc]
    elif args.limit is not None:
        studies = studies[: args.limit]

    tasks = [(s, cfg) for s in studies]
    results = []
    if args.workers > 1:
        with Pool(processes=args.workers) as pool:
            for meta in tqdm(pool.imap_unordered(_worker, tasks), total=len(tasks),
                             desc="Converting studies"):
                results.append(meta)
    else:
        for task in tqdm(tasks, desc="Converting studies"):
            results.append(_worker(task))

    n_ok = sum(r.get("status") == "ok" for r in results)
    n_skipped = sum(bool(r.get("skipped")) for r in results)
    failures = [r for r in results if r.get("status") != "ok"]
    n_slices = sum(r.get("n_slices_saved", 0) for r in results)
    n_pos_cases = sum(bool(r.get("is_positive")) for r in results)
    suspect = [r for r in results if r.get("suspect_mask")]
    flips = Counter(r.get("seg_inplane_transform") for r in results if r.get("seg_inplane_transform"))

    print(
        f"\nConverted {n_ok}/{len(results)} studies ({n_skipped} already done), "
        f"{n_pos_cases} with lesions, {n_slices} slices written."
    )
    if flips:
        print("SEG in-plane geometry: " + ", ".join(f"{name} {n}" for name, n in flips.most_common()))
    if suspect:
        print(
            f"\n!! {len(suspect)} studies have a lesion mask that never exceeds "
            f"SUV {SUSPECT_LESION_SUV} -- check these before training:"
        )
        for r in suspect[:10]:
            print(f"  - {r.get('case_id')}: peak SUV in mask {r.get('lesion_suv_max'):.2f}")
        if len(suspect) > 10:
            print(f"  ... and {len(suspect) - 10} more (grep suspect_mask in {METADATA_CSV})")
    if failures:
        print(f"{len(failures)} failed:")
        for r in failures[:20]:
            print(f"  - {r.get('case_id') or r.get('patient_id')}: {r.get('error')}")
        if len(failures) > 20:
            print(f"  ... and {len(failures) - 20} more (see each case's {META_NAME})")

    if args.qc is not None:
        print("\nQC detail:")
        for r in results:
            if r.get("status") == "ok":
                print(
                    f"  {r['case_id']}: PET {r['pet_shape']} spacing {np.round(r['pet_spacing'], 2).tolist()}, "
                    f"SUV factor {r.get('suv_factor', 1.0):.3e}, SUV max {r['pet_suv_max']:.1f}, "
                    f"lesion voxels {r['lesion_voxels']}, slices saved {r['n_slices_saved']}"
                )
        return 0 if not failures else 1

    if args.stage == "all" and not args.shard and args.limit is None:
        build_splits(args.out_dir, args.n_splits, args.split_seed, args.split_level,
                     drop_suspect=args.drop_suspect)
    elif args.stage == "all":
        print("Partial run: rerun with --stage splits once every shard has finished.")

    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
