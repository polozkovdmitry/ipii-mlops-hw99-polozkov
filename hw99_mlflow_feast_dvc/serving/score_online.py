"""
Online-скоринг: customer_id -> Feast get_online_features (Redis) -> PyFunc @Champion.

Берёт несколько заказов из test_fraud.parquet (как будто пришёл запрос на скоринг с
order_id / customer_id), дотягивает feature-frame из online store, проверяет его контрактом
common/schemas.py:OrderTransactionInput и скорит моделью models:/OlistGuard_FraudClassifier@Champion.
Ответ — common/schemas.py:FraudPredictionResponse.

    uv run python serving/score_online.py --n 10
"""

import argparse
import os
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from feast import FeatureStore
from mlflow.tracking import MlflowClient
from pydantic import ValidationError

HW_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HW_DIR / "training"))
sys.path.insert(0, str(HW_DIR.parent / "common"))

from model_features import CAT_FEATURES, FEAST_FEATURE_REFS, FEATURE_COLS, LABEL, to_feature_frame  # noqa: E402
from schemas import FraudPredictionResponse, OrderTransactionInput  # noqa: E402

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
# Сервер с S3-хранилищем отдаёт клиенту presigned URL на http://minio:9000 (внутреннее имя
# docker-сети), с хоста оно не резолвится и загрузка зависает. Качаем через прокси MLflow.
os.environ.setdefault("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "false")
REGISTERED_MODEL_NAME = "OlistGuard_FraudClassifier"
CHAMPION_ALIAS = "Champion"
MODEL_URI = f"models:/{REGISTERED_MODEL_NAME}@{CHAMPION_ALIAS}"
DATA_PATH = HW_DIR.parent / "common" / "data" / "test_fraud.parquet"

# Пороги бизнес-действия по P(fraud)
REJECT_THRESHOLD = 0.8
REVIEW_THRESHOLD = 0.3


def sample_requests(n: int) -> pd.DataFrame:
    df = pd.read_parquet(DATA_PATH)
    frauds = df[df[LABEL] == 1].sample(n // 2, random_state=0)
    normal = df[df[LABEL] == 0].sample(n - len(frauds), random_state=0)
    return pd.concat([frauds, normal]).reset_index(drop=True)


def action_for(score: float) -> str:
    if score >= REJECT_THRESHOLD:
        return "REJECT"
    if score >= REVIEW_THRESHOLD:
        return "MANUAL_REVIEW"
    return "APPROVE"


def count_offline_mismatches(online: pd.DataFrame, offline: pd.DataFrame) -> int:
    """Сколько значений online-признаков отличается от тех, на которых считался датасет."""
    mismatches = 0
    for col in FEATURE_COLS:
        a, b = online[col].to_numpy(), offline[col].to_numpy()
        if col in CAT_FEATURES:
            mismatches += int((a.astype(str) != b.astype(str)).sum())
        else:
            mismatches += int((~np.isclose(a.astype(float), b.astype(float))).sum())
    return mismatches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args()

    requests = sample_requests(args.n)

    store = FeatureStore(repo_path=str(HW_DIR / "feature_store"))
    online = store.get_online_features(
        features=FEAST_FEATURE_REFS,
        entity_rows=[{"customer_id": cid} for cid in requests["customer_id"]],
    ).to_df()
    missing = online[FEATURE_COLS].isna().any(axis=1).sum()
    if missing:
        raise SystemExit(f"{missing} клиентов без признаков в Redis: выполните feast materialize")

    # Контракт входа из common/schemas.py
    valid_idx = []
    for i, row in enumerate(online[FEATURE_COLS].to_dict("records")):
        ids = requests.loc[i, ["order_id", "customer_id", "customer_unique_id"]].to_dict()
        try:
            OrderTransactionInput(**ids, **row)
            valid_idx.append(i)
        except ValidationError as exc:
            print(f"[!] {ids['order_id']}: не проходит OrderTransactionInput, пропущен: {exc.errors()[0]['msg']}")
    requests, online = requests.loc[valid_idx].reset_index(drop=True), online.loc[valid_idx].reset_index(drop=True)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model = mlflow.pyfunc.load_model(MODEL_URI)
    version = MlflowClient().get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS).version
    scores = np.asarray(model.predict(to_feature_frame(online)), dtype=float)

    responses = [
        FraudPredictionResponse(
            order_id=order_id,
            fraud_probability=float(score),
            is_fraud=bool(score >= 0.5),
            action=action_for(score),
            model_version=f"{REGISTERED_MODEL_NAME}/v{version}",
        )
        for order_id, score in zip(requests["order_id"], scores)
    ]

    out = pd.DataFrame([r.model_dump(include={"order_id", "fraud_probability", "action"}) for r in responses])
    out["order_id"] = out["order_id"].str[:8]
    out = pd.concat([out, online[["customer_state", "total_payment_value", "max_installments", "freight_ratio"]]], axis=1)
    out["true_is_fraud"] = requests[LABEL]

    pd.set_option("display.width", 200)
    print(f"[✓] {MODEL_URI} (v{version}), feature-frame из Feast online store (Redis)")
    print(f"[✓] Расхождений online-признаков с офлайн-датасетом: {count_offline_mismatches(online, requests)}")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
