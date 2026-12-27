"""공개 제조 데이터셋(NASA C-MAPSS FD001~FD004, UCI AI4I 2020) 다운로드 및 Parquet 변환 스크립트.

실행 예시:
    .venv/bin/python -m ml.data.download
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw"
CMAPSS_RAW_DIR = RAW_DIR / "cmapss"

CMAPSS_BASE_URL = (
    "https://huggingface.co/datasets/DeveloperMindset123/"
    "CMAPSS_Jet_Engine_Simulated_Data/resolve/main"
)
AI4I_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"

CMAPSS_COLS = (
    ["unit_id", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"]
    + [f"s{i}" for i in range(1, 22)]
)


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[건너뜀] 이미 존재함: {dest.name} ({dest.stat().st_size:,} bytes)")
        return
    print(f"[다운로드] {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "factotwin-ai/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        dest.write_bytes(resp.read())
    print(f"[완료] {dest.name} ({dest.stat().st_size:,} bytes)")


def download_cmapss(subsets: tuple[str, ...] = ("FD001", "FD002", "FD003", "FD004")) -> None:
    for sub in subsets:
        for prefix in ("train", "test", "RUL"):
            fname = f"{prefix}_{sub}.txt"
            txt_path = CMAPSS_RAW_DIR / fname
            _download_file(f"{CMAPSS_BASE_URL}/{fname}", txt_path)

            pq_path = CMAPSS_RAW_DIR / f"{prefix}_{sub}.parquet"
            if not pq_path.exists():
                if prefix == "RUL":
                    df = pd.read_csv(txt_path, sep=r"\s+", header=None, names=["rul_true"])
                    df["unit_id"] = range(1, len(df) + 1)
                    df = df[["unit_id", "rul_true"]]
                else:
                    df = pd.read_csv(txt_path, sep=r"\s+", header=None, names=CMAPSS_COLS)
                    df["unit_id"] = df["unit_id"].astype("int32")
                    df["cycle"] = df["cycle"].astype("int32")
                df.to_parquet(pq_path, index=False)
                print(f"  -> Parquet 변환: {pq_path.name} ({len(df):,}행)")


def download_ai4i2020() -> None:
    csv_path = RAW_DIR / "ai4i2020.csv"
    pq_path = RAW_DIR / "ai4i2020.parquet"
    _download_file(AI4I_URL, csv_path)
    if not pq_path.exists():
        df = pd.read_csv(csv_path)
        df.to_parquet(pq_path, index=False)
        print(f"  -> Parquet 변환: {pq_path.name} ({len(df):,}행)")


def main() -> None:
    download_cmapss()
    download_ai4i2020()
    print("[종료] 공개 제조 데이터셋 준비 완료")


if __name__ == "__main__":
    main()
