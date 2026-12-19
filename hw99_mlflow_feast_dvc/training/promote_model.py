"""
Скрипт регистрации модели в MLflow Model Registry и присвоения алиаса Champion.
HW99: Model Registry Promotion.

    uv run python training/promote_model.py <RUN_ID>   # run_id родительского run (optuna_study_master)
    uv run python training/promote_model.py            # последний optuna_study_master в эксперименте
"""

import os
import sys

import mlflow
from mlflow.tracking import MlflowClient

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = "olistguard_fraud_hpo"
REGISTERED_MODEL_NAME = "OlistGuard_FraudClassifier"
CHAMPION_ALIAS = "Champion"


def promote_to_champion(run_id: str):
    """
    Регистрирует модель из запуска run_id и назначает алиас Champion.
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()

    model_uri = f"runs:/{run_id}/model"
    print(f"[*] Регистрация модели из {model_uri} в Model Registry...")

    model_version = mlflow.register_model(model_uri, REGISTERED_MODEL_NAME)
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS, model_version.version)

    # Метрики run'а — в теги версии, чтобы в Registry было видно, за что она Champion
    run = client.get_run(run_id)
    for key in ("best_pr_auc", "test_pr_auc", "test_roc_auc"):
        if key in run.data.metrics:
            client.set_model_version_tag(REGISTERED_MODEL_NAME, model_version.version, key,
                                         f"{run.data.metrics[key]:.4f}")

    print(f"[✓] {REGISTERED_MODEL_NAME} v{model_version.version} -> @{CHAMPION_ALIAS} "
          f"(models:/{REGISTERED_MODEL_NAME}@{CHAMPION_ALIAS})")
    return model_version


def latest_study_run_id() -> str:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME],
        filter_string="attributes.run_name = 'optuna_study_master' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
        output_format="list",
    )
    if not runs:
        raise SystemExit(f"В эксперименте {EXPERIMENT_NAME} нет завершённого optuna_study_master")
    return runs[0].info.run_id


if __name__ == "__main__":
    promote_to_champion(sys.argv[1] if len(sys.argv) > 1 else latest_study_run_id())
