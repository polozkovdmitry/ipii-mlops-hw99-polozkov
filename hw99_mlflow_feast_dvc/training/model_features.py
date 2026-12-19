"""
Контракт признаков модели: общий для обучения (train_optuna.py), Feast (features.py)
и online-скоринга (serving/score_online.py), чтобы feature-frame собирался одинаково.

Признаки — колонки датасета из выданного common/prepare_fraud_dataset.py, они же поля
common/schemas.py:OrderTransactionInput без идентификаторов (совпадение проверяет тест).
"""

import pandas as pd

ID_COLS = ["order_id", "customer_id", "customer_unique_id"]
TIMESTAMP_COL = "order_purchase_timestamp"
LABEL = "is_fraud"

CAT_FEATURES = ["customer_state", "seller_state_first"]
INT_FEATURES = [
    "is_interstate_order",
    "total_items_count",
    "max_installments",
    "payment_sequential_count",
    "has_credit_card",
    "has_voucher",
    "has_boleto",
    "order_hour",
    "order_dayofweek",
]
FLOAT_FEATURES = [
    "total_products_price",
    "total_freight_value",
    "freight_ratio",
    "total_payment_value",
    "max_product_weight_g",
]

# Порядок — как в OrderTransactionInput
FEATURE_COLS = [
    "customer_state",
    "seller_state_first",
    "is_interstate_order",
    "total_items_count",
    "total_products_price",
    "total_freight_value",
    "freight_ratio",
    "total_payment_value",
    "max_installments",
    "payment_sequential_count",
    "has_credit_card",
    "has_voucher",
    "has_boleto",
    "max_product_weight_g",
    "order_hour",
    "order_dayofweek",
]

# В online все признаки модели отдаёт Feast (FeatureView customer_order_features)
FEATURE_VIEW_NAME = "customer_order_features"
FEAST_FEATURE_REFS = [f"{FEATURE_VIEW_NAME}:{name}" for name in FEATURE_COLS]


def to_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Колонки в порядке FEATURE_COLS: категориальные -> str, остальные -> float64."""
    frame = df[FEATURE_COLS].copy()
    for col in FEATURE_COLS:
        frame[col] = frame[col].astype(str) if col in CAT_FEATURES else frame[col].astype("float64")
    return frame
