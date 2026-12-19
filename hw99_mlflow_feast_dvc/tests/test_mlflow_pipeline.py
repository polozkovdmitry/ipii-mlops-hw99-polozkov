"""
Тесты для проверки Feast Feature Store и пайплайна MLflow.
HW99: Feast and MLflow Tests.
"""

from pathlib import Path
import os

import numpy as np
import pandas as pd
import pytest
import yaml


def test_feast_config_exists():
    """Проверка конфигурации Feast feature_store.yaml."""
    cfg_path = Path("feature_store/feature_store.yaml")
    assert cfg_path.exists()
    content = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert content["project"] == "olistguard_features"
    assert "online_store" in content
    assert content["online_store"]["type"] == "redis"
    assert content.get("offline_store", {}).get("type") == "file"


def test_dvc_pipeline_file():
    """Проверка манифеста DVC pipeline."""
    dvc_file = Path("dvc_pipeline/dvc.yaml")
    assert dvc_file.exists()
    content = yaml.safe_load(dvc_file.read_text(encoding="utf-8"))
    assert "stages" in content
    assert "preprocess" in content["stages"]


def test_hpo_nested_mlflow_run(tmp_path, monkeypatch):
    """Один Optuna trial пишет nested MLflow run с метрикой val_pr_auc."""
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setenv("HPO_FAST", "1")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")

    import train_optuna as train_mod

    def _tiny_data():
        rng = np.random.default_rng(42)
        n = 400
        df = pd.DataFrame({col: rng.uniform(1, 100, n) for col in train_mod.FEATURE_COLS})
        # Чуть более отделимый сигнал, чем чистый шум
        score = (
            0.02 * df["total_payment_value"]
            + 0.3 * df["max_installments"]
            + rng.normal(0, 1, n)
        )
        df["is_fraud"] = (score > np.quantile(score, 0.92)).astype(int)
        if df["is_fraud"].sum() < 5:
            df.loc[df.index[:10], "is_fraud"] = 1
        return df

    monkeypatch.setattr(train_mod, "load_data", _tiny_data)
    train_mod.MLFLOW_TRACKING_URI = tracking_uri
    train_mod.run_hpo_study(n_trials=1)

    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    exp = client.get_experiment_by_name(train_mod.EXPERIMENT_NAME)
    assert exp is not None
    runs = client.search_runs([exp.experiment_id], max_results=20)
    assert len(runs) >= 2, "Ожидались parent + nested child runs"

    child_with_metric = [
        r
        for r in runs
        if r.data.metrics.get("val_pr_auc") is not None
        and r.info.run_name
        and r.info.run_name.startswith("trial_")
    ]
    assert child_with_metric, "Нет nested trial-run с метрикой val_pr_auc"
    assert child_with_metric[0].data.metrics["val_pr_auc"] > 0.0


def test_pyfunc_predict_uses_model(tmp_path):
    """Custom PyFunc должен возвращать predict_proba модели, а не нули."""
    from catboost import CatBoostClassifier
    from pyfunc_model import FraudPyFuncModel

    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {
            "f1": rng.normal(size=120),
            "f2": rng.normal(size=120),
        }
    )
    y = (X["f1"] + X["f2"] > 0).astype(int)
    model = CatBoostClassifier(iterations=30, depth=3, verbose=False)
    model.fit(X, y)
    model_path = tmp_path / "m.cbm"
    model.save_model(str(model_path))

    wrapper = FraudPyFuncModel()
    context = type("Ctx", (), {"artifacts": {"catboost_model": str(model_path)}})()
    wrapper.load_context(context)
    preds = wrapper.predict(context, X.head(10))
    assert len(preds) == 10
    assert not np.allclose(preds, 0.0), "PyFunc вернул нули — реализуйте predict_proba"
    expected = model.predict_proba(X.head(10))[:, 1]
    np.testing.assert_allclose(preds, expected, rtol=1e-5)


# --- Дополнительные тесты (сверх шаблона) ---------------------------------------


def test_model_features_match_common_schema():
    """Признаки модели = поля контракта common/schemas.py:OrderTransactionInput без идентификаторов."""
    from model_features import FEATURE_COLS, ID_COLS
    from schemas import OrderTransactionInput

    assert FEATURE_COLS == [f for f in OrderTransactionInput.model_fields if f not in ID_COLS]


def test_feast_definitions_match_model_features():
    """FeatureView отдаёт ровно те признаки, которые ждёт модель, в том же порядке."""
    from features import customer_entity, customer_order_fv
    from model_features import FEATURE_COLS, FEATURE_VIEW_NAME

    assert customer_entity.join_key == "customer_id"
    assert customer_order_fv.name == FEATURE_VIEW_NAME
    assert [f.name for f in customer_order_fv.features] == FEATURE_COLS


def test_feast_source_from_common_dataset(tmp_path):
    """Источник Feast собирается из train/test parquet формата common/prepare_fraud_dataset.py."""
    from build_customer_features import build
    from features import customer_order_fv
    from feast.types import Float64, Int64, String

    from model_features import FEATURE_COLS, ID_COLS, LABEL, TIMESTAMP_COL

    rng = np.random.default_rng(0)

    def part(prefix, start, n):
        df = pd.DataFrame({
            "order_id": [f"{prefix}_o{i}" for i in range(n)],
            "customer_id": [f"{prefix}_c{i}" for i in range(n)],
            "customer_unique_id": [f"u{i}" for i in range(n)],
            TIMESTAMP_COL: pd.date_range(start, periods=n, freq="h"),
            "customer_state": "SP",
            "seller_state_first": "RJ",
        })
        for col in FEATURE_COLS[2:]:
            df[col] = rng.integers(0, 5, n).astype("int32" if col.startswith("order_") else "int64")
        for col in ("total_products_price", "total_freight_value", "freight_ratio",
                    "total_payment_value", "max_product_weight_g"):
            df[col] = rng.uniform(1, 100, n)
        df[LABEL] = 0
        return df[ID_COLS + [TIMESTAMP_COL] + FEATURE_COLS + [LABEL]]

    part("tr", "2017-06-01", 5).to_parquet(tmp_path / "train_fraud.parquet", index=False)
    part("te", "2018-02-01", 3).to_parquet(tmp_path / "test_fraud.parquet", index=False)

    src = build(tmp_path)
    assert len(src) == 8 and src["customer_id"].is_unique
    assert list(src.columns) == ["customer_id", "event_timestamp", "created_timestamp"] + FEATURE_COLS
    assert src["customer_id"].is_monotonic_increasing
    expected_dtype = {String: "object", Int64: "int64", Float64: "float64"}
    for field in customer_order_fv.features:
        assert str(src[field.name].dtype) == expected_dtype[field.dtype], field.name


def test_promote_sets_champion_alias(tmp_path, monkeypatch):
    """HPO -> регистрация -> alias Champion -> загрузка models:/...@Champion как PyFunc."""
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("HPO_FAST", "1")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")

    import mlflow
    import promote_model
    import train_optuna as train_mod

    rng = np.random.default_rng(7)
    n = 300
    df = pd.DataFrame({col: rng.uniform(1, 100, n) for col in train_mod.FEATURE_COLS})
    df["is_fraud"] = (df["total_payment_value"] > 90).astype(int)
    monkeypatch.setattr(train_mod, "load_data", lambda: df)
    monkeypatch.setattr(train_mod, "MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setattr(promote_model, "MLFLOW_TRACKING_URI", tracking_uri)

    run_id = train_mod.run_hpo_study(n_trials=1)
    version = promote_model.promote_to_champion(run_id)

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    champion = client.get_model_version_by_alias(promote_model.REGISTERED_MODEL_NAME, "Champion")
    assert champion.version == version.version

    mlflow.set_tracking_uri(tracking_uri)
    loaded = mlflow.pyfunc.load_model(f"models:/{promote_model.REGISTERED_MODEL_NAME}@Champion")
    preds = np.asarray(loaded.predict(train_mod.to_feature_frame(df)))
    assert len(preds) == n
    assert np.all((preds >= 0) & (preds <= 1))
    is_pos = df["is_fraud"].to_numpy() == 1
    assert preds[is_pos].mean() > preds[~is_pos].mean(), "Модель из Registry должна разделять классы"
