"""Generate notebooks/colab_runner.ipynb (the notebook only calls the CLI; no duplicated logic).

Usage::

    python scripts/build_colab_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CELLS: list[tuple[str, str]] = [
    ("markdown", """# Yelp review score regression - Colab runner

This notebook **only calls the project CLI** (`python -m yelp_regression.*`). All logic lives in `src/`.

**Before running**
1. On your PC: `python scripts/make_colab_bundle.py` creates `dist/yelp_regression_code.zip`.
   Upload it to Google Drive folder `MyDrive/yelp_regression/` (or change `DRIVE_DIR` below).
2. Kaggle data (choose one):
   * add a Colab **Secret** (key icon on the left) named `KAGGLE_API_TOKEN` whose value is the `KGAT_...` token
     from kaggle.com > Settings > API Tokens > Generate New Token, and enable *Notebook access* for it
     (legacy alternative: two secrets `KAGGLE_USERNAME` + `KAGGLE_KEY` from kaggle.json), **or**
   * upload `yelp_academic_dataset_review.json` to `MyDrive/yelp_regression/raw/`, **or**
   * upload an already prepared `data/processed/main/` folder to `MyDrive/yelp_regression/data/processed/main/`.
3. *Runtime > Change runtime type > A100 GPU* (Colab Pro).

Outputs (processed splits, checkpoints, metrics, figures) are written **directly to Drive**, so an
interrupted session can resume with `--resume`. Review text must not be redistributed (Yelp Dataset terms)."""),
    ("code", """# ---- settings -------------------------------------------------------------
DRIVE_DIR = "/content/drive/MyDrive/yelp_regression"   # change if you use another folder
CODE_ZIP = f"{DRIVE_DIR}/yelp_regression_code.zip"
PROJECT = "/content/CSW"
PROFILE_CFG = "configs/main.yaml"
"""),
    ("code", """!nvidia-smi
from google.colab import drive
drive.mount("/content/drive")"""),
    ("code", """import os, shutil, zipfile
if os.path.exists(PROJECT):
    shutil.rmtree(PROJECT)
with zipfile.ZipFile(CODE_ZIP) as z:
    z.extractall(PROJECT)
os.chdir(PROJECT)
# torch is preinstalled on Colab; pin the library versions this project was tested with.
!pip -q install -e . "transformers==5.22.1" "datasets==5.2.0" "accelerate==1.16.0"
!python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))\""""),
    ("code", """# Paths: data/artifacts/results on Drive (survive disconnects); raw file + HF cache on local disk.
os.environ.update({
    "YELP_PROJECT_ROOT": PROJECT,
    "YELP_DATA_DIR": f"{DRIVE_DIR}/data/processed",
    "YELP_ARTIFACTS_DIR": f"{DRIVE_DIR}/artifacts",
    "YELP_RESULTS_DIR": f"{DRIVE_DIR}/results",
    "YELP_RAW_REVIEW_PATH": "/content/raw/yelp_academic_dataset_review.json",
    "HF_HOME": "/content/hf_cache",
    "PYTHONIOENCODING": "utf-8",
})
!python -m pytest -q"""),
    ("markdown", """## 1. Data (Kaggle Yelp Open Dataset)
Skipped automatically if the processed `main` manifest already exists on Drive (splits are immutable)."""),
    ("code", """import glob, subprocess
main_manifest = f"{DRIVE_DIR}/data/processed/main/manifest.json"
raw = os.environ["YELP_RAW_REVIEW_PATH"]
if os.path.exists(main_manifest):
    print("Processed main data found on Drive - skipping download.")
else:
    os.makedirs("/content/raw", exist_ok=True)
    drive_raw = f"{DRIVE_DIR}/raw/yelp_academic_dataset_review.json"
    if os.path.exists(drive_raw):
        print("Copying raw file from Drive ..."); shutil.copy(drive_raw, raw)
    else:
        from google.colab import userdata
        def _secret(name):
            try:
                return userdata.get(name)
            except Exception:  # secret missing or notebook access not granted
                return None
        token = _secret("KAGGLE_API_TOKEN")              # new-style KGAT_... token
        if token:
            os.environ["KAGGLE_API_TOKEN"] = token
        elif _secret("KAGGLE_USERNAME") and _secret("KAGGLE_KEY"):  # legacy kaggle.json credentials
            os.environ["KAGGLE_USERNAME"] = _secret("KAGGLE_USERNAME")
            os.environ["KAGGLE_KEY"] = _secret("KAGGLE_KEY")
        else:
            raise RuntimeError("Add the Colab secret KAGGLE_API_TOKEN (and enable notebook access), "
                               "or upload the raw JSON to Drive under raw/.")
        subprocess.run(["pip", "-q", "install", "-U", "kaggle"], check=True)  # new tokens need a recent client
        subprocess.run(["kaggle", "--version"], check=True)
        subprocess.run(["kaggle", "datasets", "download", "-d", "yelp-dataset/yelp-dataset",
                        "-f", "yelp_academic_dataset_review.json", "-p", "/content/raw"], check=True)
        for z in glob.glob("/content/raw/*.zip"):
            with zipfile.ZipFile(z) as zz:
                zz.extractall("/content/raw")
            os.remove(z)
    print(os.listdir("/content/raw"))"""),
    ("code", """!python -m yelp_regression.data --config configs/main.yaml
!python -m yelp_regression.data --config configs/pilot.yaml
!python -m yelp_regression.eda --config configs/main.yaml"""),
    ("markdown", """## 2. Smoke + pilot (pipeline / GPU check - not reported)
Smoke uses synthetic data. Pilot trains BERT on 8k reviews to measure real throughput; **do not evaluate pilot test**."""),
    ("code", """!python -m yelp_regression.data --config configs/smoke.yaml
!python -m yelp_regression.train --config configs/smoke.yaml --model bert --loss mse --max-steps 5
!python -m yelp_regression.train --config configs/pilot.yaml --model bert --loss mse --resume
!python -m yelp_regression.run_experiments --config configs/pilot.yaml --stage status"""),
    ("markdown", """## 3. Main training (train + validation only)
Core = E01 Mean, E02 TF-IDF+Ridge, E03 BERT, E04 RoBERTa, E05 DistilBERT (MSE).
`--resume` continues interrupted runs and skips completed ones - re-run the cell after a disconnect."""),
    ("code", """!python -m yelp_regression.run_experiments --config configs/main.yaml --suite core --stage train --resume"""),
    ("markdown", """### Optional extension (decide BEFORE looking at any test result)
E06-E08 = Smooth L1 versions. Recommended: train them now so that all runs are locked together."""),
    ("code", """RUN_EXTENSION = True
if RUN_EXTENSION:
    !python -m yelp_regression.run_experiments --config configs/main.yaml --suite extension --stage train --resume"""),
    ("code", """!python -m yelp_regression.run_experiments --config configs/main.yaml --stage status"""),
    ("markdown", """## 4. Lock protocol, then evaluate the test set ONCE
After locking, no further tuning. The lock records exactly which runs are tested."""),
    ("code", """!python -m yelp_regression.run_experiments --config configs/main.yaml --suite core --stage lock
if RUN_EXTENSION:
    !python -m yelp_regression.run_experiments --config configs/main.yaml --suite extension --stage lock"""),
    ("code", """!python -m yelp_regression.run_experiments --config configs/main.yaml --suite core --stage test
if RUN_EXTENSION:
    !python -m yelp_regression.run_experiments --config configs/main.yaml --suite extension --stage test"""),
    ("markdown", """## 5. Report"""),
    ("code", """!python -m yelp_regression.report --config configs/main.yaml
from IPython.display import Markdown, display
display(Markdown(open(f"{DRIVE_DIR}/results/main/summary/comparison.md", encoding="utf-8").read()))"""),
    ("code", """# Download results (metrics, figures; no model weights) to your PC
shutil.make_archive("/content/results_main", "zip", f"{DRIVE_DIR}/results/main")
print("Saved /content/results_main.zip - also available on Drive under results/main")"""),
]


FOLLOWUP_CELLS: list[tuple[str, str]] = [
    ("markdown", """# Follow-up: uniform linear regression head (E09-E11)

Trains BERT, RoBERTa and DistilBERT with the **same** head - first-token vector -> Dropout(0.1) ->
`Linear(hidden, 1)` - MSE loss, identical data / hyper-parameters / seed as E03-E05.

This experiment was decided **after** the core/extension test results were seen, so it is locked in its
own `PROTOCOL_LOCK_linear_head.json` and reported in a separate *Follow-up (exploratory)* section; the main
results (E01-E08) are not changed.

**Before running**
1. Upload the new `yelp_regression_code.zip` (built on 2026-11-29 or later) to your Drive folder, replacing the old one.
2. The folder must still contain `data/processed/main/` and `results/main/` from the main run (it does if you
   used the main notebook with the same `DRIVE_DIR`). No Kaggle download is needed.
3. *Runtime > Change runtime type > GPU* (L4 or A100). Expected time on an L4: ~45 min for the three runs."""),
    ("code", """# ---- settings -------------------------------------------------------------
DRIVE_DIR = "/content/drive/MyDrive/CSW"   # the folder that holds data/, results/, artifacts/ and the zip
CODE_ZIP = f"{DRIVE_DIR}/yelp_regression_code.zip"
PROJECT = "/content/CSW"
"""),
    ("code", """!nvidia-smi
from google.colab import drive
drive.mount("/content/drive")"""),
    ("code", """import os, shutil, zipfile
if os.path.exists(PROJECT):
    shutil.rmtree(PROJECT)
with zipfile.ZipFile(CODE_ZIP) as z:
    z.extractall(PROJECT)
os.chdir(PROJECT)
assert os.path.exists("tests/test_linear_head.py"), "Old zip: upload the new yelp_regression_code.zip first"
!pip -q install -e . "transformers==5.22.1" "datasets==5.2.0" "accelerate==1.16.0"
os.environ.update({
    "YELP_PROJECT_ROOT": PROJECT,
    "YELP_DATA_DIR": f"{DRIVE_DIR}/data/processed",
    "YELP_ARTIFACTS_DIR": f"{DRIVE_DIR}/artifacts",
    "YELP_RESULTS_DIR": f"{DRIVE_DIR}/results",
    "HF_HOME": "/content/hf_cache",
    "PYTHONIOENCODING": "utf-8",
})
!python -m pytest -q"""),
    ("markdown", """## 1. Check that the main data and runs are the ones already tested
`--verify` re-checks the split fingerprints; the status table must show E01-E08 with test COMPLETE."""),
    ("code", """!python -m yelp_regression.data --config configs/main.yaml --verify
!python -m yelp_regression.run_experiments --config configs/main.yaml --stage status"""),
    ("markdown", """## 2. Train E09-E11 (train + validation only)
Re-run this cell after a disconnect: `--resume` continues interrupted runs and skips completed ones."""),
    ("code", """!python -m yelp_regression.run_experiments --config configs/main.yaml --suite linear_head --stage train --resume
!python -m yelp_regression.run_experiments --config configs/main.yaml --stage status"""),
    ("markdown", """## 3. Lock the follow-up, then evaluate its test set once"""),
    ("code", """!python -m yelp_regression.run_experiments --config configs/main.yaml --suite linear_head --stage lock
!python -m yelp_regression.run_experiments --config configs/main.yaml --suite linear_head --stage test"""),
    ("markdown", """## 4. Report (main tables unchanged + new follow-up section)"""),
    ("code", """!python -m yelp_regression.report --config configs/main.yaml
from IPython.display import Markdown, display
md = open(f"{DRIVE_DIR}/results/main/summary/comparison.md", encoding="utf-8").read()
display(Markdown(md[md.find("## Follow-up"):]))"""),
    ("code", """# Download: results/main (metrics, predictions, figures, no model weights)
shutil.make_archive("/content/results_main", "zip", f"{DRIVE_DIR}/results/main")
print("Saved /content/results_main.zip - also on Drive under results/main")"""),
]


def _write(cells: list[tuple[str, str]], name: str, gpu: str) -> None:
    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": gpu},
                     "kernelspec": {"display_name": "Python 3", "name": "python3"},
                     "language_info": {"name": "python"}},
        "cells": [],
    }
    for i, (kind, src) in enumerate(cells):
        cell = {"cell_type": kind, "id": f"cell-{i:02d}", "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        nb["cells"].append(cell)
    out = ROOT / "notebooks" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


def main() -> None:
    _write(CELLS, "colab_runner.ipynb", "A100")
    _write(FOLLOWUP_CELLS, "colab_followup_linear_head.ipynb", "L4")


if __name__ == "__main__":
    main()
