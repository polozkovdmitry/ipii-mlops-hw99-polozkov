"""
Скрипт оптимизации гиперпараметров через Optuna с логированием в MLflow.
HW99: Optuna + MLflow Nested Runs.

    uv run python training/train_optuna.py --n-trials 10

Структура в MLflow (эксперимент olistguard_fraud_hpo):
    optuna_study_master            # родительский run: лучшие параметры, метрики на holdout, PyFunc-модель
    ├── trial_0 (nested)           # depth / learning_rate / l2_leaf_reg, val_pr_auc (среднее по фолдам)
    ├── trial_1 (nested)
    └── ...
"""

import argparse
import os
import tempfile
from pathlib import Path

import catboost
import mlflow
import numpy as np
import optuna
import pandas as pd
import sklearn
import yaml
from catboost import CatBoostClassifier
from mlflow.models import infer_signature
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from model_features import CAT_FEATURES, FEATURE_COLS, LABEL, to_feature_frame
from pyfunc_model import FraudPyFuncModel

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = "olistguard_fraud_hpo"
# Presigned URL от сервера указывают на http://minio:9000 (имя внутри docker-сети) и с хоста
# недоступны — артефакты передаём через прокси MLflow (--serve-artifacts).
os.environ.setdefault("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "false")
os.environ.setdefault("MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD", "false")

HW_DIR = Path(__file__).resolve().parents[1]
# repo/common/data — выход выданного common/prepare_fraud_dataset.py, рядом с папкой ДЗ
# (было parents[3]: указывало на уровень выше репозитория)
DATA_DIR = Path(__file__).resolve().parents[2] / "common" / "data"
DVC_LOCK = HW_DIR / "dvc_pipeline" / "dvc.lock"

FAST = os.getenv("HPO_FAST") == "1"           # для тестов: меньше фолдов и итераций
N_FOLDS = 2 if FAST else 3
ITERATIONS = 50 if FAST else 300
HPO_MAX_ROWS = int(os.getenv("HPO_MAX_ROWS", "250000"))  # потолок строк для CV (стратифицированная подвыборка); финальная модель — на всём train
SEED = 42

__all__ = ["FEATURE_COLS", "CAT_FEATURES", "load_data", "run_hpo_study"]


def _read_split(split: str) -> pd.DataFrame:
    path = DATA_DIR / f"{split}_fraud.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} не найден. Соберите датасет: cd dvc_pipeline && uv run dvc repro"
        )
    return pd.read_parquet(path)


def load_data() -> pd.DataFrame:
    return _read_split("train")


def load_holdout() -> pd.DataFrame:
    return _read_split("test")


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return to_feature_frame(df), df[LABEL].astype(int)


def _dvc_data_md5() -> dict:
    """md5 выходов DVC (dvc.lock) — связь MLflow run с версией данных."""
    if not DVC_LOCK.exists():
        return {}
    lock = yaml.safe_load(DVC_LOCK.read_text(encoding="utf-8"))
    tags = {}
    for out in lock.get("stages", {}).get("preprocess", {}).get("outs", []):
        tags[f"dvc_md5_{Path(out['path']).stem}"] = out.get("md5", "")
    return tags


def _new_model(params: dict, scale_pos_weight: float) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=ITERATIONS,
        **params,
        scale_pos_weight=scale_pos_weight,
        cat_features=CAT_FEATURES,
        random_seed=SEED,
        verbose=False,
    )


def run_hpo_study(n_trials: int = 5):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_data()
    X, y = split_xy(df)

    n_neg = (y == 0).sum()
    n_pos = (y == 1).sum()
    scale_pos_weight = float(n_neg / max(n_pos, 1))

    # Подвыборка для кросс-валидации (стратифицированная, доля фрода сохраняется)
    if len(X) > HPO_MAX_ROWS:
        X_cv, _, y_cv, _ = train_test_split(X, y, train_size=HPO_MAX_ROWS, stratify=y, random_state=SEED)
    else:
        X_cv, y_cv = X, y

    with mlflow.start_run(run_name="optuna_study_master") as parent_run:
        mlflow.set_tags({"stage": "hpo", **_dvc_data_md5()})
        mlflow.log_params({
            "n_trials": n_trials,
            "scale_pos_weight": scale_pos_weight,
            "n_folds": N_FOLDS,
            "iterations": ITERATIONS,
            "train_rows": len(X),
            "hpo_cv_rows": len(X_cv),
            "features": ",".join(FEATURE_COLS),
            "cat_features": ",".join(CAT_FEATURES),
        })

        def objective(trial: optuna.Trial) -> float:
            params = {
                "depth": trial.suggest_int("depth", 4, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            }
            with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
                mlflow.log_params(params)
                mlflow.set_tag("optuna_trial", trial.number)

                skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
                pr_aucs, roc_aucs = [], []
                for fold, (tr_idx, va_idx) in enumerate(skf.split(X_cv, y_cv)):
                    model = _new_model(params, scale_pos_weight)
                    model.fit(X_cv.iloc[tr_idx], y_cv.iloc[tr_idx])
                    proba = model.predict_proba(X_cv.iloc[va_idx])[:, 1]
                    pr_aucs.append(average_precision_score(y_cv.iloc[va_idx], proba))
                    roc_aucs.append(roc_auc_score(y_cv.iloc[va_idx], proba))
                    mlflow.log_metric("fold_pr_auc", pr_aucs[-1], step=fold)

                mean_pr_auc = float(np.mean(pr_aucs))
                mlflow.log_metrics({
                    "val_pr_auc": mean_pr_auc,
                    "val_pr_auc_std": float(np.std(pr_aucs)),
                    "val_roc_auc": float(np.mean(roc_aucs)),
                })
            print(f"    trial_{trial.number}: {params} -> val_pr_auc={mean_pr_auc:.4f}")
            return mean_pr_auc

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(objective, n_trials=n_trials)

        print(f"[✓] Лучший Trial: {study.best_trial.number}, PR-AUC: {study.best_value:.4f}")
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_pr_auc", study.best_value)

        # Финальная модель: лучшие параметры, весь train
        best_model = _new_model(study.best_params, scale_pos_weight)
        best_model.fit(X, y)

        # Проверка на отложенном по времени периоде (test_fraud.parquet: заказы 2018 года)
        if not FAST:
            X_test, y_test = split_xy(load_holdout())
            proba = best_model.predict_proba(X_test)[:, 1]
            test_metrics = {
                "test_pr_auc": average_precision_score(y_test, proba),
                "test_roc_auc": roc_auc_score(y_test, proba),
                "test_rows": float(len(X_test)),
            }
            mlflow.log_metrics(test_metrics)
            print(f"[✓] Holdout: PR-AUC={test_metrics['test_pr_auc']:.4f}, ROC-AUC={test_metrics['test_roc_auc']:.4f}")

        # Логирование Custom PyFunc: CatBoost (.cbm) как артефакт + код обёртки
        with tempfile.TemporaryDirectory() as tmp:
            cbm_path = Path(tmp) / "catboost_model.cbm"
            best_model.save_model(str(cbm_path))
            example = X.head(5)
            signature = infer_signature(example, best_model.predict_proba(example)[:, 1])
            mlflow.pyfunc.log_model(
                name="model",
                python_model=FraudPyFuncModel(),
                artifacts={"catboost_model": str(cbm_path)},
                code_paths=[str(Path(__file__).with_name("pyfunc_model.py"))],
                signature=signature,
                input_example=example,
                pip_requirements=[
                    f"mlflow=={mlflow.__version__}",
                    f"catboost=={catboost.__version__}",
                    f"pandas=={pd.__version__}",
                    f"numpy=={np.__version__}",
                    f"scikit-learn=={sklearn.__version__}",
                ],
            )
        print("[✓] Лучшая модель залогирована в MLflow Artifacts (Custom PyFunc).")
        print(f"[✓] run_id родительского run: {parent_run.info.run_id}")
        return parent_run.info.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=10)
    run_hpo_study(n_trials=parser.parse_args().n_trials)
