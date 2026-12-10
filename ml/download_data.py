"""Download and extract the Kaggle Sparkov Credit Card Fraud Detection dataset.

Source dataset on Kaggle: kartik2112/fraud-detection
Contains Sparkov-generated credit card transactions with merchant, category,
amount, cardholder & merchant coordinates, timestamps, and fraud labels.

Resolution order:
1. Skip if data/raw/fraudTrain.csv and data/raw/fraudTest.csv already exist.
2. If Kaggle credentials exist (~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY),
   download directly via Kaggle API.
3. Otherwise download the verified public HuggingFace mirror of the exact Kaggle
   Sparkov zip archive (santosh3110/credit_card_fraud_transactions, ~1.05M rows)
   and perform a strict chronological split (75% train / 25% out-of-time test).
"""

from __future__ import annotations

import os
import subprocess
import zipfile
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
ZIP_PATH = RAW_DIR / "credit_card_fraud_transactions.zip"
MIRROR_URL = (
    "https://huggingface.co/datasets/santosh3110/"
    "credit_card_fraud_transactions/resolve/main/credit_card_fraud_transactions.zip"
)
REQUIRED_FILES = ("fraudTrain.csv", "fraudTest.csv")


def _has_kaggle_credentials() -> bool:
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    env_creds = bool(os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"))
    return kaggle_json.exists() or env_creds


def _download_from_url(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with destination.open("wb") as handle, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            desc=destination.name,
        ) as progress:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
                    progress.update(len(chunk))


def _extract_csvs(zip_path: Path, target_dir: Path) -> list[Path]:
    print(f"Extracting CSVs from {zip_path.name} -> {target_dir} ...")
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            filename = Path(member.filename).name
            if not filename or not filename.lower().endswith(".csv") or filename.startswith("._"):
                continue
            out_path = target_dir / filename
            with zf.open(member) as src, out_path.open("wb") as dst:
                while True:
                    buf = src.read(1024 * 1024)
                    if not buf:
                        break
                    dst.write(buf)
            print(f"  Extracted {out_path} ({out_path.stat().st_size / (1024*1024):.1f} MB)")
            extracted.append(out_path)
    return extracted


def _split_chronologically(combined_csv: Path, train_csv: Path, test_csv: Path) -> None:
    print(f"Performing strict chronological 75/25 split on {combined_csv.name}...")
    df = pd.read_csv(combined_csv)
    if "unix_time" not in df.columns or df["unix_time"].isna().any():
        dt = pd.to_datetime(df["trans_date_trans_time"], errors="coerce")
        df["unix_time"] = dt.astype("int64") // 10**9
    df = df.sort_values("unix_time", kind="mergesort").reset_index(drop=True)
    split_idx = int(len(df) * 0.75)
    df.iloc[:split_idx].to_csv(train_csv, index=False)
    df.iloc[split_idx:].to_csv(test_csv, index=False)
    print(f"  Saved train ({split_idx:,} rows) -> {train_csv}")
    print(f"  Saved test  ({len(df) - split_idx:,} rows) -> {test_csv}")
    combined_csv.unlink(missing_ok=True)


def ensure_dataset() -> tuple[Path, Path]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    train_csv = RAW_DIR / "fraudTrain.csv"
    test_csv = RAW_DIR / "fraudTest.csv"

    if train_csv.exists() and test_csv.exists():
        print("Kaggle Sparkov dataset already present in data/raw/.")
        return train_csv, test_csv

    if _has_kaggle_credentials():
        try:
            print("Attempting download via Kaggle CLI (kartik2112/fraud-detection)...")
            subprocess.run(
                [
                    "kaggle",
                    "datasets",
                    "download",
                    "-d",
                    "kartik2112/fraud-detection",
                    "-p",
                    str(RAW_DIR),
                ],
                check=True,
            )
            downloaded = next(RAW_DIR.glob("*.zip"), None)
            if downloaded:
                _extract_csvs(downloaded, RAW_DIR)
                downloaded.unlink(missing_ok=True)
        except Exception as exc:
            print(f"Kaggle CLI fallback triggered ({exc}); using public mirror...")

    if not (train_csv.exists() and test_csv.exists()):
        print("Downloading Kaggle Sparkov dataset mirror from HuggingFace...")
        _download_from_url(MIRROR_URL, ZIP_PATH)
        extracted = _extract_csvs(ZIP_PATH, RAW_DIR)
        ZIP_PATH.unlink(missing_ok=True)
        if not (train_csv.exists() and test_csv.exists()) and len(extracted) == 1:
            _split_chronologically(extracted[0], train_csv, test_csv)

    if not (train_csv.exists() and test_csv.exists()):
        raise RuntimeError("Failed to materialize fraudTrain.csv and fraudTest.csv in data/raw/.")

    return train_csv, test_csv


if __name__ == "__main__":
    train_path, test_path = ensure_dataset()
    print(f"Ready:\n  Train: {train_path}\n  Test : {test_path}")
