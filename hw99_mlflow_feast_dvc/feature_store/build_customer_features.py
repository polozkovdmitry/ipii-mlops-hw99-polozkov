"""
Сборка офлайн-источника Feast (data/customer_features.parquet) из подготовленного датасета.

Берёт train/test parquet из common/data (выход common/prepare_fraud_dataset.py) и оставляет
ключ customer_id, время заказа (event_timestamp) и признаки модели с типами FeatureView.

Запуск (стадия DVC `customer_features`):
    python feature_store/build_customer_features.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

HW_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HW_DIR / "training"))

from model_features import CAT_FEATURES, FEATURE_COLS, FLOAT_FEATURES, INT_FEATURES, TIMESTAMP_COL  # noqa: E402

DEFAULT_INPUT_DIR = HW_DIR.parent / "common" / "data"
DEFAULT_OUTPUT = HW_DIR / "feature_store" / "data" / "customer_features.parquet"

KEYS = ["customer_id", "event_timestamp"]


def build(input_dir: Path) -> pd.DataFrame:
    parts = [pd.read_parquet(input_dir / f"{split}_fraud.parquet", columns=["customer_id", TIMESTAMP_COL] + FEATURE_COLS)
             for split in ("train", "test")]
    df = pd.concat(parts, ignore_index=True).rename(columns={TIMESTAMP_COL: "event_timestamp"})
    df = df.drop_duplicates(KEYS).sort_values(KEYS, kind="mergesort").reset_index(drop=True)
    df["created_timestamp"] = df["event_timestamp"]
    for col in CAT_FEATURES:
        df[col] = df[col].astype(str)
    for col in INT_FEATURES:
        df[col] = df[col].astype("int64")
    for col in FLOAT_FEATURES:
        df[col] = df[col].astype("float64")
    return df[KEYS + ["created_timestamp"] + FEATURE_COLS]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    df = build(args.input_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output, index=False)
    print(f"[✓] {len(df)} строк, {df['customer_id'].nunique()} клиентов, "
          f"{df['event_timestamp'].min()} .. {df['event_timestamp'].max()} -> {args.output}")


if __name__ == "__main__":
    main()
