"""실측 산업 데이터셋(UCI 421 Scania APS Failure, UCI 791 MetroPT-3) 수집 및 Parquet 변환기.

실행 예시:
    .venv/bin/python -u -m ml.data.download_real_industrial
    .venv/bin/python -u -m ml.data.download_real_industrial --force --keep-raw
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw"

SCANIA_ZIP_URL = "https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip"
METROPT3_ZIP_URL = "https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip"

SCANIA_DIR = RAW_DIR / "scania_aps"
METRO_DIR = RAW_DIR / "metropt3"


def _stream_download(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "factotwin-ai-downloader/1.0"})
    print(f"[다운로드 시작] {url}")
    with urllib.request.urlopen(req, timeout=180) as resp:
        total_str = resp.headers.get("Content-Length")
        total_bytes = int(total_str) if total_str and total_str.isdigit() else 0
        downloaded = 0
        last_mb = 0
        with tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                cur_mb = downloaded // (1024 * 1024)
                if cur_mb - last_mb >= 40:
                    last_mb = cur_mb
                    if total_bytes > 0:
                        print(f"  - 진행률: {cur_mb}MB / {total_bytes // (1024 * 1024)}MB ({downloaded * 100.0 / total_bytes:.1f}%)")
                    else:
                        print(f"  - 진행률: {cur_mb}MB")
    shutil.move(str(tmp_path), str(dest))
    print(f"[다운로드 완료] {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")


def _read_scania_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Scania CSV 상단 라이선스 주석을 건너뛰고 class, 헤더 줄부터 안전하게 파싱합니다."""
    lines = raw_bytes.decode("utf-8", errors="ignore").splitlines()
    header_idx = -1
    for i, line in enumerate(lines[:100]):
        if line.strip().lower().startswith("class,"):
            header_idx = i
            break
    if header_idx < 0:
        raise ValueError("Scania APS CSV에서 'class,' 헤더 줄을 찾지 못했습니다.")
    body = "\n".join(lines[header_idx:])
    df = pd.read_csv(io.StringIO(body), na_values=["na", "NA", ""], low_memory=False)
    labels = df["class"].astype(str).str.strip().str.lower()
    y = labels.map({"neg": 0, "pos": 1})
    if y.isna().any():
        bad = labels[y.isna()].unique().tolist()
        raise ValueError(f"Scania APS 라벨 파싱 실패: {bad}")
    sensor_cols = [c for c in df.columns if c != "class"]
    cols_dict: dict[str, Any] = {"target": y.astype("int8")}
    for col in sensor_cols:
        cols_dict[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
    return pd.DataFrame(cols_dict)


def download_scania_aps(*, force: bool = False, keep_raw: bool = False) -> Path:
    train_pq = SCANIA_DIR / "train.parquet"
    test_pq = SCANIA_DIR / "test.parquet"
    if train_pq.exists() and test_pq.exists() and not force:
        n_tr = len(pd.read_parquet(train_pq, columns=["target"]))
        n_te = len(pd.read_parquet(test_pq, columns=["target"]))
        print(f"[건너뜀] Scania APS 존재함: train={n_tr:,}, test={n_te:,}")
        return SCANIA_DIR

    SCANIA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = SCANIA_DIR / "scania_aps.zip"
    if not zip_path.exists() or force:
        _stream_download(SCANIA_ZIP_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        print(f"[압축 내부] Scania APS: {names}")
        tr_name = next((n for n in names if "training" in n.lower() and n.lower().endswith(".csv")), None)
        te_name = next((n for n in names if "test" in n.lower() and n.lower().endswith(".csv")), None)
        if not tr_name or not te_name:
            raise FileNotFoundError(f"Scania CSV 파일을 압축에서 찾지 못했습니다: {names}")

        tr_df = _read_scania_csv_bytes(zf.read(tr_name))
        te_df = _read_scania_csv_bytes(zf.read(te_name))
        tr_df.to_parquet(train_pq, engine="pyarrow", compression="snappy", index=False)
        te_df.to_parquet(test_pq, engine="pyarrow", compression="snappy", index=False)
        meta: dict[str, Any] = {
            "source": "UCI 421 APS Failure at Scania Trucks",
            "url": SCANIA_ZIP_URL,
            "train_rows": int(len(tr_df)),
            "train_pos": int(tr_df["target"].sum()),
            "test_rows": int(len(te_df)),
            "test_pos": int(te_df["target"].sum()),
            "sensor_count": int(tr_df.shape[1] - 1),
        }
        (SCANIA_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[완료] Scania APS Parquet 저장: train={meta['train_rows']:,} (pos={meta['train_pos']:,}), "
            f"test={meta['test_rows']:,} (pos={meta['test_pos']:,}), sensors={meta['sensor_count']}"
        )

    if not keep_raw and zip_path.exists():
        zip_path.unlink()
        print(f"[정리] 원본 zip 삭제: {zip_path.name}")
    return SCANIA_DIR


def _try_extract_pdf_text(pdf_path: Path) -> str:
    """pdftotext 또는 pypdf가 설치된 경우 설명 PDF의 텍스트를 추출합니다."""
    if shutil.which("pdftotext"):
        try:
            res = subprocess.run(
                ["pdftotext", str(pdf_path), "-"],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout[:4000]
        except Exception:
            pass
    try:
        import pypdf  # type: ignore[import-not-found]

        reader = pypdf.PdfReader(str(pdf_path))
        return "\n".join((p.extract_text() or "") for p in reader.pages[:4])[:4000]
    except Exception:
        return ""


def download_metropt3(*, force: bool = False, keep_raw: bool = False) -> Path:
    pq_path = METRO_DIR / "telemetry.parquet"
    if pq_path.exists() and not force:
        n_rows = len(pd.read_parquet(pq_path, columns=["timestamp"]))
        print(f"[건너뜀] MetroPT-3 존재함: {n_rows:,}행")
        return METRO_DIR

    METRO_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = METRO_DIR / "metropt3.zip"
    if not zip_path.exists() or force:
        _stream_download(METROPT3_ZIP_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        print(f"[압축 내부] MetroPT-3: {names}")
        csv_name = next((n for n in names if n.lower().endswith(".csv")), None)
        pdf_name = next((n for n in names if n.lower().endswith(".pdf")), None)
        if not csv_name:
            raise FileNotFoundError(f"MetroPT-3 CSV를 압축에서 찾지 못했습니다: {names}")

        if pdf_name:
            pdf_out = METRO_DIR / Path(pdf_name).name
            pdf_out.write_bytes(zf.read(pdf_name))
            excerpt = _try_extract_pdf_text(pdf_out)
            if excerpt:
                (METRO_DIR / "description_excerpt.txt").write_text(excerpt, encoding="utf-8")
                print(f"[참고] 설명 PDF 텍스트 추출 저장: description_excerpt.txt ({len(excerpt)}자)")
            if not keep_raw:
                pdf_out.unlink()

        print(f"[변환] MetroPT-3 CSV({csv_name}) -> Parquet 변환 중...")
        with zf.open(csv_name) as f:
            df = pd.read_csv(f, low_memory=False)
        # 불필요한 인덱스 컬럼('Unnamed: 0') 제거
        drop_cols = [c for c in df.columns if c.startswith("Unnamed") or c == ""]
        if drop_cols:
            df = df.drop(columns=drop_cols)
        if "timestamp" not in df.columns:
            raise ValueError(f"timestamp 컬럼 없음: {df.columns.tolist()}")
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        sensor_cols = [c for c in df.columns if c != "timestamp"]
        for col in sensor_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
        df.to_parquet(pq_path, engine="pyarrow", compression="snappy", index=False)

        meta = {
            "source": "UCI 791 MetroPT-3 Dataset (CC BY 4.0)",
            "url": METROPT3_ZIP_URL,
            "rows": int(len(df)),
            "sensor_cols": sensor_cols,
            "time_min": str(df["timestamp"].min()),
            "time_max": str(df["timestamp"].max()),
        }
        (METRO_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[완료] MetroPT-3 Parquet 저장: {meta['rows']:,}행, 센서 {len(sensor_cols)}개, "
            f"기간 {meta['time_min']} ~ {meta['time_max']}, "
            f"용량 {pq_path.stat().st_size / (1024 * 1024):.1f} MB"
        )

    if not keep_raw and zip_path.exists():
        zip_path.unlink()
        print(f"[정리] 원본 zip 삭제: {zip_path.name}")
    return METRO_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="실측 산업 데이터셋(Scania APS, MetroPT-3) 수집 및 변환")
    parser.add_argument("--force", action="store_true", help="기존 Parquet 파일이 있어도 다시 수집")
    parser.add_argument("--keep-raw", action="store_true", help="원본 zip 파일 보관")
    args = parser.parse_args()

    download_scania_aps(force=args.force, keep_raw=args.keep_raw)
    download_metropt3(force=args.force, keep_raw=args.keep_raw)
    print("[전체 완료] 실측 산업 데이터셋 준비 완료")


if __name__ == "__main__":
    main()
