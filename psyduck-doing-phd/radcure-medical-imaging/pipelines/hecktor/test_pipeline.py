#!/usr/bin/env python3
"""
End-to-end pipeline: download HECKTOR test1 from S3, process with image_processor,
build nnUNet test dataset, run prediction and evaluation (Dice + viz).

All paths are configurable via environment variables or script defaults.

Usage:
    # Use defaults (see CONFIG below)
    python -m pipelines.hecktor.test_pipeline

    # Override via env
    export HECKTOR_S3_URI=s3://my-bucket/HECKTOR/test1.zip
    export HECKTOR_DOWNLOAD_DIR=/path/to/hecktor/test1
    export HECKTOR_UNZIPPED_DIR=/path/to/hecktor/test1/unzipped
    export NNUNET_WORK_DIR=/path/to/work/nnunet_hecktor_test1
    export DATASET_ID=152
    python -m pipelines.hecktor.test_pipeline

    # Use existing unzipped cases (skip download and unzip, run process + build dataset)
    export HECKTOR_CASES_ROOT=/path/to/hecktor/test1/unzipped/test1
    export NNUNET_WORK_DIR=/path/to/work/nnunet_hecktor_test1
    python -m pipelines.hecktor.test_pipeline

    # Only run prediction (dataset and model already exist)
    export DATASET_FOLDER=/path/to/work/nnunet_hecktor_test1/Dataset152_TotalSegmentator
    export NNUNET_WORK_DIR=/path/to/work/nnunet_hecktor_test1
    python -m pipelines.hecktor.test_pipeline --predict-only

    # Predict using a different dataset's trained model (e.g. Dataset366 model on Dataset152 images)
    export NNUNET_RETRAIN_PATH=/path/to/nnunet_retrain_radcure366
    export DATASET_ID=366
    export DATASET_FOLDER=/path/to/nnunet_hecktor_test1/Dataset152_TotalSegmentator
    export NNUNET_WORK_DIR=/path/to/nnunet_hecktor_test1
    python -m pipelines.hecktor.test_pipeline --predict-only

    # Store predictions/eval outside Dataset152 (e.g. Test3 retrain folder)
    export HECKTOR_EVAL_OUTPUT_DIR=/path/to/nnunet_radheck_test_3_retrain/hecktor_validation
    python -m pipelines.hecktor.test_pipeline --predict-only

    # Evaluate existing predictions only (no re-predict)
    python -m pipelines.hecktor.test_pipeline --eval-only
"""

import os
import sys
import json
import shutil
import argparse
from pathlib import Path
from typing import Optional, Set
from urllib.parse import urlparse
from image_processor.utils.attribution import print_attribution

# Try to load .env
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Set short TMPDIR early to avoid "AF_UNIX path too long" in multiprocessing (must be before any spawn)
_tmp = os.environ.get("TMPDIR") or os.environ.get("TEMP") or ""
if not _tmp or len(os.path.abspath(_tmp)) > 60:
    os.environ["TMPDIR"] = "/tmp"
    os.environ["TEMP"] = "/tmp"

# -----------------------------------------------------------------------------
# Configurable paths (env overrides)
# -----------------------------------------------------------------------------
DEFAULT_S3_URI = "s3://xisca-lab/HECKTOR/test1.zip"
DEFAULT_DOWNLOAD_DIR = "/media/HDD_8TB/xisca/dataset/hecktor/test1"
DEFAULT_UNZIPPED_DIR = "/media/HDD_8TB/xisca/dataset/hecktor/test1/unzipped"
DEFAULT_WORK_DIR = "/media/HDD_8TB/xisca/work/nnunet_hecktor_test1"
DEFAULT_DATASET_ID = "152"
DEFAULT_ORGAN_DICTIONARY_PATH = None  # will use env ORGAN_DICTIONARY_PATH or MAIN_PATH/radcure_dictionary.json

CONFIG = {
    "s3_uri": os.getenv("HECKTOR_S3_URI", DEFAULT_S3_URI),
    "download_dir": os.getenv("HECKTOR_DOWNLOAD_DIR", DEFAULT_DOWNLOAD_DIR),
    "unzipped_dir": os.getenv("HECKTOR_UNZIPPED_DIR", DEFAULT_UNZIPPED_DIR),
    "work_dir": os.getenv("NNUNET_WORK_DIR", DEFAULT_WORK_DIR),
    "dataset_id": os.getenv("HECKTOR_DATASET_ID", os.getenv("DATASET_ID", DEFAULT_DATASET_ID)),
    "organ_dictionary_path": os.getenv("ORGAN_DICTIONARY_PATH") or (os.path.join(os.getenv("MAIN_PATH", ""), "radcure_dictionary.json") if os.getenv("MAIN_PATH") else None),
    "nnunet_path": os.getenv("NNUNET_PATH", "/path/to/nnUNet"),
    "skip_download": os.getenv("HECKTOR_SKIP_DOWNLOAD", "").lower() in ("1", "true", "yes"),
    "skip_process": os.getenv("HECKTOR_SKIP_PROCESS", "").lower() in ("1", "true", "yes"),
    "skip_predict": os.getenv("HECKTOR_SKIP_PREDICT", "").lower() in ("1", "true", "yes"),
    "cases_root": os.getenv("HECKTOR_CASES_ROOT", "").strip() or None,
}


def hecktor_case_processor_memory_kwargs():
    """
    Keyword arguments for CaseProcessor to limit RAM/disk during HECKTOR runs.

    Environment:
        HECKTOR_CLEANUP_INTERMEDIATES — default ``1`` (true). Set ``0`` / ``false`` / ``no`` to keep
            ``total_segmentator_output/`` and the per-case PDF under each case.
        HECKTOR_TS_NR_THR_SAVING — default ``1`` if unset (lower RAM when saving). Set ``default`` for
            TotalSegmentator's built-in default (passes ``None``).
        HECKTOR_TS_NR_THR_RESAMP — optional; unset or ``default`` for library default.
    """
    cleanup_raw = os.environ.get("HECKTOR_CLEANUP_INTERMEDIATES", "1").strip().lower()
    hecktor_cleanup_intermediates = cleanup_raw not in ("0", "false", "no")

    def _ts_threads(var_name: str, default_if_unset):
        if var_name not in os.environ:
            return default_if_unset
        s = os.environ[var_name].strip()
        if not s or s.lower() in ("default", "none", "auto"):
            return None
        return int(s)

    return {
        "hecktor_cleanup_intermediates": hecktor_cleanup_intermediates,
        "segmentator_nr_thr_saving": _ts_threads("HECKTOR_TS_NR_THR_SAVING", 1),
        "segmentator_nr_thr_resamp": _ts_threads("HECKTOR_TS_NR_THR_RESAMP", None),
    }


def parse_s3_uri(uri: str):
    """Parse s3://bucket/key into (bucket, key)."""
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {uri}")
    bucket = parsed.netloc
    key = parsed.path.lstrip("/")
    return bucket, key


def download_from_s3(s3_uri: str, local_path: str, region: str = "eu-west-1") -> str:
    """Download a single file from S3 to local_path."""
    import boto3
    bucket, key = parse_s3_uri(s3_uri)
    os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
    print(f"Downloading s3://{bucket}/{key} -> {local_path}")
    client = boto3.client("s3", region_name=region)
    client.download_file(bucket, key, local_path)
    print(f"Downloaded: {local_path}")
    return local_path


def detect_hecktor_cases_root(unpacked_parent_dir: str, max_depth: int = 4) -> str:
    """
    Find the directory whose immediate children are HECKTOR case folders.

    Handles archives that unpack to e.g. ``unzipped/Task 1/CHUM-001/`` (CT + mask at case level)
    or ``unzipped/CHUM-001/`` directly. Skips ``__MACOSX``. Uses BFS so a wrapper folder like
    ``Task 1`` is found even when ``__MACOSX`` is also at the top level.
    """
    from collections import deque

    from image_processor.conventions import get_hecktor_paths

    def dir_contains_hecktor_case_folders(directory: str) -> bool:
        try:
            names = os.listdir(directory)
        except OSError:
            return False
        for name in names:
            if name.startswith(".") or name == "__MACOSX":
                continue
            case_folder = os.path.join(directory, name)
            if not os.path.isdir(case_folder):
                continue
            paths = get_hecktor_paths(case_folder, name)
            if os.path.isfile(paths["path_ct"]) and os.path.isfile(paths["path_mask"]):
                return True
        return False

    start = os.path.abspath(unpacked_parent_dir)
    if not os.path.isdir(start):
        raise FileNotFoundError(f"Not a directory: {start}")
    q = deque([(start, 0)])
    seen = {os.path.realpath(start)}
    while q:
        d, depth = q.popleft()
        if dir_contains_hecktor_case_folders(d):
            return d
        if depth >= max_depth:
            continue
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for name in sorted(names):
            if name.startswith(".") or name == "__MACOSX":
                continue
            sub = os.path.join(d, name)
            if not os.path.isdir(sub):
                continue
            r = os.path.realpath(sub)
            if r in seen:
                continue
            seen.add(r)
            q.append((sub, depth + 1))
    raise FileNotFoundError(
        f"No HECKTOR case folders under {unpacked_parent_dir} "
        f"(expected each case dir to contain {{id}}__CT.nii.gz and {{id}}.nii.gz; searched up to depth {max_depth})."
    )


def unzip_and_detect_cases_root(zip_path: str, unzipped_dir: str) -> str:
    """Unzip and return cases_root for HECKTOR (handles ``Task 1/`` and similar wrappers)."""
    from image_processor.io.file_handler import FileHandler

    FileHandler.unzip_file(zip_path, unzipped_dir)
    return detect_hecktor_cases_root(unzipped_dir)


def _find_nnunet_plans_source(preprocessed_dataset_dir: str, configuration: str):
    """Return path to nnUNet plans JSON under nnUNet_preprocessed/DatasetXXX, if present."""
    for candidate in (
        f"nnUNetPlans_{configuration}.json",
        "nnUNetPlans.json",
    ):
        path = os.path.join(preprocessed_dataset_dir, candidate)
        if os.path.isfile(path):
            return path
    if os.path.isdir(preprocessed_dataset_dir):
        for name in os.listdir(preprocessed_dataset_dir):
            if name.startswith("nnUNetPlans") and name.endswith(".json"):
                return os.path.join(preprocessed_dataset_dir, name)
    return None


def _trainer_output_dirs(results_dataset_dir: str, model_output_dir: str):
    dirs = []
    if os.path.isdir(model_output_dir):
        dirs.append(model_output_dir)
    if os.path.isdir(results_dataset_dir):
        for sub in os.listdir(results_dataset_dir):
            if "__nnUNetPlans__" in sub:
                tdir = os.path.join(results_dataset_dir, sub)
                if os.path.isdir(tdir) and tdir not in dirs:
                    dirs.append(tdir)
    return dirs


def _copy_into_trainer_dirs(src: str, trainer_dirs, dest_name: str) -> bool:
    """Copy src to dest_name in each trainer dir if dest is missing. Returns True if any copy ran."""
    copied = False
    for tdir in trainer_dirs:
        dst = os.path.join(tdir, dest_name)
        if os.path.isfile(dst):
            continue
        if not os.path.isfile(src):
            continue
        os.makedirs(tdir, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"Copied {dest_name} to {dst}")
        copied = True
    return copied


def _ensure_trained_model_artifacts(
    config,
    model_output_dir: str,
    results_dataset_dir: str,
    prediction_dataset_folder: str,
    using_external_model: bool,
) -> None:
    """
    nnUNetv2_predict expects plans.json and dataset.json in the trained model folder.

    When predicting on another dataset (e.g. model 650 on Dataset152), copy artifacts from
    the *training* dataset (650), not from the prediction folder.
    """
    model_dataset_name = f"Dataset{config.dataset_id}_TotalSegmentator"
    trainer_dirs = _trainer_output_dirs(results_dataset_dir, model_output_dir)
    if not trainer_dirs:
        os.makedirs(model_output_dir, exist_ok=True)
        trainer_dirs = [model_output_dir]

    # dataset.json — label schema of the trained model
    dataset_json_dst = os.path.join(model_output_dir, "dataset.json")
    if not os.path.isfile(dataset_json_dst):
        dataset_json_sources = [
            os.path.join(config.main_retrain_path, "nnUNet_raw", model_dataset_name, "dataset.json"),
        ]
        train_folder = os.getenv("RADHECK_TRAIN_DATASET_FOLDER", "").strip()
        if train_folder:
            dataset_json_sources.insert(0, os.path.join(train_folder, "dataset.json"))
        if not using_external_model:
            dataset_json_sources.insert(0, os.path.join(prediction_dataset_folder, "dataset.json"))
        for src in dataset_json_sources:
            if _copy_into_trainer_dirs(src, trainer_dirs, "dataset.json"):
                break

    # plans.json — from nnUNet_preprocessed after plan step
    plans_dst = os.path.join(model_output_dir, "plans.json")
    if not os.path.isfile(plans_dst):
        preprocessed_dir = os.path.join(
            config.main_retrain_path, "nnUNet_preprocessed", model_dataset_name
        )
        plans_src = _find_nnunet_plans_source(preprocessed_dir, config.configuration)
        if plans_src:
            _copy_into_trainer_dirs(plans_src, trainer_dirs, "plans.json")

    if not os.path.isfile(os.path.join(model_output_dir, "plans.json")):
        preprocessed_dir = os.path.join(
            config.main_retrain_path, "nnUNet_preprocessed", model_dataset_name
        )
        raise FileNotFoundError(
            f"plans.json not found in {model_output_dir} and no plans file under {preprocessed_dir}. "
            "Run training plan for dataset "
            f"{config.dataset_id} first: python train_nnunet.py --step plan "
            f"(with DATASET_FOLDER pointing at Dataset{config.dataset_id}_TotalSegmentator)."
        )
    if not os.path.isfile(os.path.join(model_output_dir, "dataset.json")):
        raise FileNotFoundError(
            f"dataset.json not found in {model_output_dir}. "
            f"Expected a copy under nnUNet_raw/{model_dataset_name}/ after prepare, "
            "or set RADHECK_TRAIN_DATASET_FOLDER to your Dataset650 folder."
        )
    print(f"Model folder OK: {model_output_dir}")


def load_hecktor_test_case_allowlist(
    manifest_path: Optional[str] = None,
) -> Optional[Set[str]]:
    """
    Load held-out HECKTOR test folder IDs from Test1 split_manifest.

    Uses ``hecktor_excluded_case_folders`` (centers excluded from train/val = Dataset152).
    """
    candidates = []
    if manifest_path:
        candidates.append(manifest_path)
    env = os.getenv("TEST5_SPLIT_MANIFEST", "").strip()
    if env:
        candidates.append(env)
    env2 = os.getenv("HECKTOR_TEST_ALLOWLIST_MANIFEST", "").strip()
    if env2:
        candidates.append(env2)
    # Bundled recovery next to repo
    repo = Path(__file__).resolve().parents[2]
    candidates.append(
        str(repo / "experiments" / "artifacts" / "test1_dataset650_split_manifest.json")
    )
    for path in candidates:
        if not path or not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as f:
            man = json.load(f)
        folders = man.get("hecktor_excluded_case_folders") or []
        if folders:
            allow = set(str(x) for x in folders)
            print(f"HECKTOR test allowlist: {len(allow)} cases from {path}")
            return allow
    return None


def build_nnunet_dataset_from_processed(
    cases_root: str,
    dataset_folder: str,
    dataset_id: str,
    organ_dictionary_path: str,
    case_allowlist: Optional[set] = None,
) -> None:
    """
    Scan cases under cases_root (each case has output/image and output/labels),
    copy into dataset_folder/imagesTs and dataset_folder/labelsTs.

    If ``case_allowlist`` is set, only those case folder names (e.g. CHUM-001) are included.
    """
    images_ts = os.path.join(dataset_folder, "imagesTs")
    labels_ts = os.path.join(dataset_folder, "labelsTs")
    os.makedirs(images_ts, exist_ok=True)
    os.makedirs(labels_ts, exist_ok=True)
    case_ids = []
    skipped_allowlist = 0
    for name in sorted(os.listdir(cases_root)):
        if name.startswith("."):
            continue
        if case_allowlist is not None and name not in case_allowlist:
            skipped_allowlist += 1
            continue
        case_folder = os.path.join(cases_root, name)
        if not os.path.isdir(case_folder):
            continue
        out_image_dir = os.path.join(case_folder, "output", "image")
        out_labels_dir = os.path.join(case_folder, "output", "labels")
        if not os.path.isdir(out_image_dir) or not os.path.isdir(out_labels_dir):
            continue
        # Expect one image file case_*_0000.nii.gz and one label file case_*_0000.nii.gz
        imgs = [f for f in os.listdir(out_image_dir) if f.endswith(".nii.gz")]
        lbls = [f for f in os.listdir(out_labels_dir) if f.endswith(".nii.gz")]
        if not imgs or not lbls:
            continue
        src_img = os.path.join(out_image_dir, imgs[0])
        src_lbl = os.path.join(out_labels_dir, lbls[0])
        # nnUNet: imagesTs case_XXX_0000.nii.gz, labelsTs case_XXX.nii.gz
        if imgs[0].endswith("_0000.nii.gz"):
            base = imgs[0].replace("_0000.nii.gz", "")
        else:
            base = imgs[0].replace(".nii.gz", "")
        dst_img = os.path.join(images_ts, imgs[0])
        dst_lbl = os.path.join(labels_ts, f"{base}.nii.gz")
        shutil.copy2(src_img, dst_img)
        # Label file from processor is case_XXX_0000.nii.gz -> save as case_XXX.nii.gz
        if lbls[0].endswith("_0000.nii.gz"):
            # copy without _0000
            shutil.copy2(src_lbl, dst_lbl)
        else:
            shutil.copy2(src_lbl, dst_lbl)
        case_ids.append(base)
    if skipped_allowlist and case_allowlist is not None:
        print(
            f"Allowlist filter: skipped {skipped_allowlist} folders not in "
            f"HECKTOR test set ({len(case_allowlist)} allowed)"
        )
    if not case_ids:
        # Diagnose: list what's under cases_root so user can see why nothing was found
        try:
            entries = [e for e in os.listdir(cases_root) if not e.startswith(".")]
            subdirs = [e for e in entries if os.path.isdir(os.path.join(cases_root, e))]
            has_output = []
            no_output = []
            for d in subdirs[:20]:
                out_img = os.path.join(cases_root, d, "output", "image")
                out_lbl = os.path.join(cases_root, d, "output", "labels")
                if os.path.isdir(out_img) and os.path.isdir(out_lbl):
                    has_output.append(d)
                else:
                    no_output.append(d)
            if len(subdirs) > 20:
                no_output.append(f"... and {len(subdirs) - 20} more")
            msg = (
                f"No processed cases found under {cases_root}\n"
                f"Expected each case folder to contain output/image/ and output/labels/ with .nii.gz files.\n"
                f"Subdirs found: {len(subdirs)}. With output: {len(has_output)}. Without output: {no_output[:5]}"
            )
        except Exception as e:
            msg = f"No processed cases found under {cases_root} (expected output/image and output/labels per case). List dir failed: {e}"
        raise FileNotFoundError(msg)
    print(f"Built nnUNet test dataset with {len(case_ids)} cases in {dataset_folder}")
    # Write dataset.json (minimal for inference)
    if organ_dictionary_path and os.path.isfile(organ_dictionary_path):
        with open(organ_dictionary_path, "r") as f:
            labels = json.load(f)
    else:
        labels = {"background": 0, "GTVp": 1}
    dataset_json = {
        "channel_names": {"0": "CT"},
        "labels": labels,
        "numTraining": 0,
        "file_ending": ".nii.gz",
        "dataset_name": f"Dataset{dataset_id}_TotalSegmentator",
        "description": "HECKTOR test1 (test set only)",
        "reference": "",
        "licence": "",
    }
    dataset_json_path = os.path.join(dataset_folder, "dataset.json")
    with open(dataset_json_path, "w") as f:
        json.dump(dataset_json, f, indent=2)
    print(f"Wrote {dataset_json_path}")


def main():
    print_attribution("HECKTOR evaluation pipeline")
    parser = argparse.ArgumentParser(description="HECKTOR test1: download, process, nnUNet predict and evaluate")
    parser.add_argument("--skip-download", action="store_true", help="Skip S3 download (use existing zip)")
    parser.add_argument("--skip-process", action="store_true", help="Skip image_processor (use existing unzipped output)")
    parser.add_argument("--skip-predict", action="store_true", help="Skip nnUNet predict and eval")
    parser.add_argument("--skip-eval-viz", action="store_true", help="Run predict but skip evaluation/visualization")
    parser.add_argument("--predict-only", action="store_true", help="Only run nnUNet prediction (and eval/viz). Requires DATASET_FOLDER and NNUNET_WORK_DIR.")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Evaluate existing predictions (Dice CSV + viz). Requires labelsTs_predicted; skips nnUNet predict.",
    )
    parser.add_argument(
        "--eval-output-dir",
        default=os.getenv("HECKTOR_EVAL_OUTPUT_DIR", os.getenv("NNUNET_EVAL_OUTPUT_DIR", "")).strip(),
        help="Write predictions and eval viz here instead of under DATASET_FOLDER "
        "(env: HECKTOR_EVAL_OUTPUT_DIR or NNUNET_EVAL_OUTPUT_DIR)",
    )
    args = parser.parse_args()
    if args.predict_only and args.eval_only:
        raise SystemExit("Use either --predict-only or --eval-only, not both.")
    cfg = CONFIG.copy()
    if args.skip_download:
        cfg["skip_download"] = True
    if args.skip_process:
        cfg["skip_process"] = True
    if args.skip_predict:
        cfg["skip_predict"] = True

    s3_uri = cfg["s3_uri"]
    download_dir = cfg["download_dir"]
    unzipped_dir = cfg["unzipped_dir"]
    work_dir = cfg["work_dir"]
    dataset_id = str(cfg["dataset_id"]).strip()
    organ_dict_path = cfg["organ_dictionary_path"]
    nnunet_path = cfg["nnunet_path"]

    # ----- Predict-only / eval-only: skip to Step 5 -----
    if args.predict_only or args.eval_only:
        dataset_folder = os.getenv("DATASET_FOLDER")
        if not dataset_folder or not os.path.isdir(dataset_folder):
            raise FileNotFoundError(
                "With --predict-only or --eval-only you must set DATASET_FOLDER to the dataset folder "
                "(e.g. .../Dataset152_TotalSegmentator) containing imagesTs and labelsTs."
            )
        work_dir = os.getenv("NNUNET_WORK_DIR") or os.path.dirname(dataset_folder)
        if not os.path.isdir(os.path.join(dataset_folder, "imagesTs")):
            raise FileNotFoundError(f"Dataset folder must contain imagesTs: {dataset_folder}")
        mode_label = "eval only" if args.eval_only else "predict only"
        print("=" * 70)
        print(f"HECKTOR test1 pipeline ({mode_label})")
        print("=" * 70)
        print(f"Dataset folder:   {dataset_folder}")
        print(f"Work dir:         {work_dir}")
        print("=" * 70)
        cfg["skip_predict"] = False
    else:
        print("=" * 70)
        print("HECKTOR test1 pipeline")
        print("=" * 70)
        print(f"S3 URI:           {s3_uri}")
        print(f"Download dir:     {download_dir}")
        print(f"Unzipped dir:     {unzipped_dir}")
        print(f"Work dir:         {work_dir}")
        print(f"Dataset ID:       {dataset_id}")
        print(f"Organ dictionary: {organ_dict_path}")
        print("=" * 70)

        # ----- Step 1 & 2: Download / Unzip, or use HECKTOR_CASES_ROOT -----
        if cfg["cases_root"]:
            # Use existing directory as cases root: skip download and unzip, run processing
            cases_root = cfg["cases_root"]
            if not os.path.isdir(cases_root):
                raise FileNotFoundError(f"HECKTOR_CASES_ROOT is set but directory not found: {cases_root}")
            print(f"Using HECKTOR_CASES_ROOT as cases root (skip download and unzip): {cases_root}")
        else:
            # ----- Step 1: Download from S3 -----
            zip_path = os.path.join(download_dir, os.path.basename(parse_s3_uri(s3_uri)[1]) or "test1.zip")
            if not cfg["skip_download"]:
                os.makedirs(download_dir, exist_ok=True)
                download_from_s3(s3_uri, zip_path)
            else:
                if not os.path.isfile(zip_path):
                    raise FileNotFoundError(f"Skip download requested but zip not found: {zip_path}")
                print(f"Using existing zip: {zip_path}")

            # ----- Step 2: Unzip -----
            if not cfg["skip_process"]:
                os.makedirs(unzipped_dir, exist_ok=True)
                cases_root = unzip_and_detect_cases_root(zip_path, unzipped_dir)
                print(f"Cases root: {cases_root}")
            else:
                if not os.path.isdir(unzipped_dir):
                    raise FileNotFoundError(f"Skip process requested but unzipped dir not found: {unzipped_dir}")
                try:
                    cases_root = detect_hecktor_cases_root(unzipped_dir)
                except FileNotFoundError:
                    # Already-processed tree: e.g. one folder whose children have output/
                    cases_root = unzipped_dir
                    entries = [e for e in os.listdir(cases_root) if not e.startswith(".")]
                    if len(entries) == 1:
                        subdir = os.path.join(cases_root, entries[0])
                        if os.path.isdir(subdir):
                            for c in os.listdir(subdir):
                                if os.path.isdir(os.path.join(subdir, c, "output")):
                                    cases_root = subdir
                                    break
                print(f"Using existing unzipped dir as cases root: {cases_root}")

        # ----- Step 3: Run image_processor (HECKTOR) -----
        # --skip-process: keep existing output/ (e.g. Test5 work tree under retrain_test5/hecktor)
        if not cfg["skip_process"]:
            from image_processor import (
                CaseProcessor,
                HECKTOR,
                TUMOR_LABEL_MODE_MERGED,
                TUMOR_LABEL_MODE_SEPARATE,
            )
            from image_processor.core.mask_generator import MaskGenerator

            # Test4/Test5: export TUMOR_LABEL_MODE=separate BACKGROUND_MODE=improved
            tumor_mode = (
                os.getenv("TUMOR_LABEL_MODE", "").strip()
                or os.getenv("HECKTOR_TUMOR_LABEL_MODE", TUMOR_LABEL_MODE_MERGED)
            ).lower()
            if tumor_mode not in (TUMOR_LABEL_MODE_MERGED, TUMOR_LABEL_MODE_SEPARATE):
                raise ValueError(
                    f"TUMOR_LABEL_MODE must be merged|separate, got {tumor_mode!r}"
                )
            bg_mode = (
                os.getenv("BACKGROUND_MODE", "").strip()
                or os.getenv(
                    "HECKTOR_BACKGROUND_MODE", MaskGenerator.BACKGROUND_MODE_IMPROVED
                )
            ).lower()
            if bg_mode not in (
                MaskGenerator.BACKGROUND_MODE_IMPROVED,
                MaskGenerator.BACKGROUND_MODE_LEGACY,
            ):
                raise ValueError(
                    f"BACKGROUND_MODE must be improved|legacy, got {bg_mode!r}"
                )
            print(
                f"HECKTOR preprocess: tumor_label_mode={tumor_mode}  "
                f"background_mode={bg_mode}"
            )

            # CaseProcessor expects main_path, aws_bucket, aws_folder (not used for HECKTOR but required)
            processor = CaseProcessor(
                main_path=work_dir,
                aws_bucket_name="dummy",
                aws_folder="dummy/",
                convention=HECKTOR,
                cases_root=cases_root,
                organ_dictionary_path=organ_dict_path,
                slice_expansion=5,
                tumor_label_mode=tumor_mode,
                background_mode=bg_mode,
                **hecktor_case_processor_memory_kwargs(),
            )
            processor.process_multiple_cases(case_ids=None)
            # Quick check: if no case has output/, processing found no cases or failed
            if cfg["cases_root"]:
                any_output = any(
                    os.path.isdir(os.path.join(cases_root, d, "output", "image"))
                    for d in os.listdir(cases_root)
                    if not d.startswith(".") and os.path.isdir(os.path.join(cases_root, d))
                )
                if not any_output:
                    from image_processor.conventions import get_hecktor_paths
                    sample = [d for d in os.listdir(cases_root) if not d.startswith(".") and os.path.isdir(os.path.join(cases_root, d))][:3]
                    hints = []
                    for d in sample:
                        p = get_hecktor_paths(os.path.join(cases_root, d), d)
                        hints.append(f"  {d}: CT exists={os.path.isfile(p['path_ct'])}, mask exists={os.path.isfile(p['path_mask'])}")
                    raise FileNotFoundError(
                        "Processing ran but no case produced output. Each case folder under HECKTOR_CASES_ROOT must contain "
                        f"{'{case_id}__CT.nii.gz'} and {'{case_id}.nii.gz'}. Sample:\n" + "\n".join(hints)
                    )
        else:
            print(f"Skip process — using existing outputs under {cases_root}")

        # ----- Step 4: Build nnUNet dataset folder (imagesTs, labelsTs) -----
        dataset_name = f"Dataset{dataset_id}_TotalSegmentator"
        dataset_folder = os.path.join(work_dir, dataset_name)
        allowlist = None
        use_allow = os.getenv("HECKTOR_TEST_ALLOWLIST", "1").strip().lower() not in (
            "0",
            "false",
            "no",
        )
        if use_allow and str(dataset_id).strip() in ("152", "0152"):
            allowlist = load_hecktor_test_case_allowlist(
                os.getenv("TEST5_SPLIT_MANIFEST", "").strip() or None
            )
        build_nnunet_dataset_from_processed(
            cases_root=cases_root,
            dataset_folder=dataset_folder,
            dataset_id=dataset_id,
            organ_dictionary_path=organ_dict_path or "",
            case_allowlist=allowlist,
        )

    # When --predict-only / --eval-only, dataset_folder and work_dir were set above
    if args.predict_only or args.eval_only:
        import re
        match = re.search(r"Dataset(\d+)_TotalSegmentator", os.path.basename(dataset_folder))
        dataset_id = match.group(1) if match else dataset_id

    # ----- Step 5: Run nnUNet predict and/or evaluation -----
    if not cfg["skip_predict"] or args.eval_only:
        # Use existing NNUNET_RETRAIN_PATH if set (e.g. path to trained model); otherwise use work_dir
        if "NNUNET_RETRAIN_PATH" not in os.environ:
            os.environ["NNUNET_RETRAIN_PATH"] = work_dir
        os.environ["DATASET_FOLDER"] = dataset_folder
        eval_output_dir = getattr(args, "eval_output_dir", "") or ""
        if eval_output_dir:
            eval_output_dir = os.path.abspath(eval_output_dir)
            os.makedirs(eval_output_dir, exist_ok=True)
            os.environ["NNUNET_EVAL_OUTPUT_DIR"] = eval_output_dir
            log_dir = os.path.join(eval_output_dir, "logs")
            print(f"Eval output dir:  {eval_output_dir}")
        else:
            log_dir = os.path.join(work_dir, "logs")
        os.environ["LOG_DIR"] = log_dir
        os.makedirs(log_dir, exist_ok=True)
        if organ_dict_path:
            os.environ["ORGAN_DICTIONARY_PATH"] = organ_dict_path
        if "DATASET_ID" not in os.environ:
            os.environ["DATASET_ID"] = dataset_id
        if nnunet_path and nnunet_path != "/path/to/nnUNet":
            os.environ["NNUNET_PATH"] = nnunet_path
        # Reload config after setting env so TrainingConfig sees them
        from nnunet_training.config import TrainingConfig
        from nnunet_training.predict_and_evaluate import (
            add_nnunet_to_path,
            predict_on_test_set,
            evaluate_predictions,
            evaluation_visualization,
            get_predictions_output_dir,
            get_eval_viz_output_dir,
        )
        config = TrainingConfig()
        add_nnunet_to_path(config.nnunet_path)
        config.setup_nnunet_environment()
        pred_dir = get_predictions_output_dir(config)

        if args.eval_only:
            if not os.path.isdir(pred_dir):
                raise FileNotFoundError(
                    f"Predictions folder not found: {pred_dir}\n"
                    "Run prediction first, or set HECKTOR_EVAL_OUTPUT_DIR to match where predictions were saved."
                )
            pred_files = [f for f in os.listdir(pred_dir) if f.endswith(".nii.gz")]
            if not pred_files:
                raise FileNotFoundError(f"No prediction files in {pred_dir}")
            print(f"\nUsing existing predictions: {pred_dir} ({len(pred_files)} cases)")
            print("\nStep 5: Evaluating predictions...")
            evaluate_predictions(config, pred_dir)
            if not args.skip_eval_viz:
                print("\nStep 5b: Running evaluation visualizations...")
                evaluation_visualization(config)
            print(f"\nPredictions: {pred_dir}")
            print(f"Dice/viz:    {get_eval_viz_output_dir(config)}")
            print(f"Logs:        {log_dir}")
        else:
            # Dataset ID from the *folder* (prediction data) vs *config* (model to use)
            import re
            match = re.search(r"Dataset(\d+)_TotalSegmentator", os.path.basename(dataset_folder))
            dataset_id_from_folder = match.group(1) if match else None
            using_external_model = (
                dataset_id_from_folder is not None
                and str(config.dataset_id) != str(dataset_id_from_folder)
            )
            if using_external_model:
                print(
                    f"Using trained model from dataset ID {config.dataset_id} to predict on "
                    f"dataset folder (ID {dataset_id_from_folder})."
                )
            model_dataset_name = f"Dataset{config.dataset_id}_TotalSegmentator"
            results_dataset_dir = os.path.join(config.main_retrain_path, "nnUNet_results", model_dataset_name)
            model_output_dir = os.path.join(
                results_dataset_dir,
                f"{config.trainer}__nnUNetPlans__{config.configuration}",
            )
            if not using_external_model and not os.path.isfile(
                os.path.join(dataset_folder, "dataset.json")
            ):
                raise FileNotFoundError(
                    f"dataset.json not found at {os.path.join(dataset_folder, 'dataset.json')}. "
                    "Ensure the dataset folder contains dataset.json (e.g. from Step 4 or from a previous run)."
                )
            _ensure_trained_model_artifacts(
                config,
                model_output_dir,
                results_dataset_dir,
                dataset_folder,
                using_external_model,
            )
            print("\nStep 5a: Running nnUNet prediction...")
            predict_on_test_set(config)
            if not args.skip_eval_viz:
                pred_dir = get_predictions_output_dir(config)
                print("\nStep 5b: Running evaluation metrics...")
                evaluate_predictions(config, pred_dir)
                print("\nStep 5c: Running evaluation visualizations...")
                evaluation_visualization(config)
            print(f"\nPredictions: {get_predictions_output_dir(config)}")
            print(f"Dice/viz:    {get_eval_viz_output_dir(config)}")
            print(f"Logs:        {log_dir}")
    else:
        print("Skipping prediction (--skip-predict). Dataset ready at:", dataset_folder)

    print("\n" + "=" * 70)
    print("Pipeline finished.")
    print("=" * 70)


if __name__ == "__main__":
    main()
