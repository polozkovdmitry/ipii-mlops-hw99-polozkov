# Последнее ДЗ (hw99): Feast + DVC + Optuna + MLflow

Решение — в [`hw99_mlflow_feast_dvc/`](hw99_mlflow_feast_dvc/README.md), текст задания — в [`hw99_mlflow_feast_dvc/TASK.md`](hw99_mlflow_feast_dvc/TASK.md).

```text
.
├── common/                     # выданный общий каталог (код не менялся)
│   ├── prepare_fraud_dataset.py, schemas.py, clickhouse_client.py, pyproject.toml
│   └── data/raw/olist.dvc      # сырые CSV Olist версионируются DVC, в git не хранятся
├── hw99_mlflow_feast_dvc/      # структура из задания (в шаблоне — hw07_mlflow_feast_dvc/)
└── .dvc/                       # DVC: remote = MinIO (s3://dvc-storage)
```

Раскладка повторяет ту, что предполагает задание: `common/` лежит рядом с папкой ДЗ,
поэтому пути `../../common` в `dvc.yaml` и `cd ../common` из README задания работают без изменений.

`common_depr/` — самодельный `common`, собранный до того, как выдали оригинальный; в git не входит (`.gitignore`).
