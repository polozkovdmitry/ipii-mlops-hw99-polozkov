# Последнее ДЗ (hw99): Feature Store (Feast), версионирование данных (DVC) и трекинг с MLflow

Текст задания — [TASK.md](TASK.md).

В шаблоне задание названо «Домашнее задание 07» и папка — `hw07_mlflow_feast_dvc/`; по нумерации курса это
последнее ДЗ, поэтому папка переименована в `hw99_mlflow_feast_dvc/`. TASK.md — текст задания без изменений.

```
[ CSV Olist (DVC) ] ──dvc repro──▶ [ common/data/{train,test}_fraud.parquet ] ──▶ [ feature_store/data/customer_features.parquet ]
                                                     │                                              │
                                                     ▼                                              ▼
                                   [ Optuna HPO + nested runs ] ──▶ MLflow         [ Feast: offline = file, online = Redis ]
                                                     │                                              │
                                                     ▼                                              ▼
                              [ Custom PyFunc ] ──register──▶ @Champion ◀── serving/score_online.py (get_online_features → predict)
```

## Отступления от задания (важно)

1. **`common/`** — выданный общий каталог (`prepare_fraud_dataset.py`, `schemas.py`, `clickhouse_client.py`),
   код не менялся. Добавлены только данные: `common/data/raw/olist.dvc` (сырые CSV под DVC) и выходы пайплайна
   в `common/data/`. Сначала `common/` не был выдан, и я собрал свой на другом датасете — он лежит в
   `../common_depr/` (в `.gitignore` и `.dvcignore`, нигде не используется).
2. **Сырые данные Olist.** Скрипт ищет CSV в кэше kagglehub или в соседних ДЗ (`find_olist_data_path`).
   Чтобы пайплайн был воспроизводимым, 6 нужных CSV скопированы в `common/data/raw/olist/`, версионируются DVC
   (`olist.dvc`), а `dvc.yaml` передаёт путь через `--data-dir`.
3. **Путь к данным в `train_optuna.py`**: в шаблоне было `parents[3] / "common"` — это уровень *выше* репозитория,
   не совпадает с `dvc.yaml` (`../../common`). Исправлено на `parents[2]`. Кроме того, при отсутствии файла
   шаблон молча обучался на случайном шуме — теперь падает с понятной ошибкой.
4. **`dvc.yaml`**: добавлены зависимость от сырых CSV и вторая стадия `customer_features` (источник для Feast).
   Выданный скрипт не принимает seed и дату сплита из CLI (зашиты: `random_seed=42`, граница `2018-01-01`),
   поэтому в `params.yaml` они записаны справочно и в `dvc.yaml` не подключены.
5. **MinIO-образы**: `minio/minio` и `minio/mc` больше не скачиваются с Docker Hub (`pull access denied`),
   заменены на `cgr.dev/chainguard/minio` и `bitnamilegacy/minio-client`.
6. **Порт MLflow** вынесен в переменную: `MLFLOW_HOST_PORT` (по умолчанию 5000). На macOS 5000 занят AirPlay Receiver.

## Структура

```text
../common/                       # выдан с заданием, код не менялся
├── prepare_fraud_dataset.py     # CSV Olist -> train/test parquet: признаки на момент заказа + метка is_fraud
├── schemas.py                   # OrderTransactionInput / FraudPredictionResponse — контракт скоринга
├── clickhouse_client.py
├── pyproject.toml
└── data/raw/olist.dvc           # 6 CSV Olist под DVC
hw99_mlflow_feast_dvc/
├── dvc_pipeline/
│   ├── dvc.yaml                 # preprocess -> customer_features
│   ├── dvc.lock                 # md5 всех входов/выходов
│   └── params.yaml              # справочно: параметры, зашитые в prepare_fraud_dataset.py
├── feature_store/
│   ├── feature_store.yaml       # offline: file, online: Redis
│   ├── features.py              # Entity customer_id + FeatureView customer_order_features
│   └── build_customer_features.py
├── training/
│   ├── model_features.py        # контракт признаков (общий для обучения, Feast и serving)
│   ├── train_optuna.py          # Optuna HPO, nested runs, финальная модель как Custom PyFunc
│   ├── pyfunc_model.py          # FraudPyFuncModel.predict -> predict_proba[:, 1]
│   └── promote_model.py         # register + alias Champion
├── serving/
│   └── score_online.py          # Feast get_online_features -> OrderTransactionInput -> PyFunc @Champion
├── tests/test_mlflow_pipeline.py
├── Dockerfile, docker-compose.yml, pyproject.toml
└── TASK.md
```

## Данные и признаки

`common/prepare_fraud_dataset.py` собирает заказы Olist (2016-09 … 2018-09): агрегаты платежей и позиций,
признаки на момент оформления заказа и синтетическую метку `is_fraud` по пяти факторам риска
(рассрочки при малой сумме, экстремальная сумма, ваучер + карта + межштатный заказ, ночная дорогая доставка,
дробление платежа) плюс фоновый шум 0.5%. Сплит по времени: train — заказы до 2018 года (44 890, фрод 3.52%),
test — 2018 год (53 775, фрод 2.58%).

Признаки модели — 16 полей `common/schemas.py:OrderTransactionInput` без идентификаторов
(совпадение проверяет тест `test_model_features_match_common_schema`):

| Тип | Признаки |
|---|---|
| Категориальные | `customer_state`, `seller_state_first` |
| Заказ | `is_interstate_order`, `total_items_count`, `total_products_price`, `total_freight_value`, `freight_ratio`, `max_product_weight_g`, `order_hour`, `order_dayofweek` |
| Оплата | `total_payment_value`, `max_installments`, `payment_sequential_count`, `has_credit_card`, `has_voucher`, `has_boleto` |

**Feast.** Entity `customer_id`, FeatureView `customer_order_features` — все 16 признаков, `event_timestamp` = время заказа.
В Olist `customer_id` выдаётся на каждый заказ (уникален), поэтому по ключу в online store лежит ровно feature-frame
заказа, и serving по TASK.md: `get_online_features` → готовый feature-frame → PyFunc.

## Запуск

Нужны Docker, [uv](https://docs.astral.sh/uv/) и Python 3.11 (uv поставит сам).

### 0. Данные

Сырые CSV в git не хранятся. Если они уже запушены в ваш MinIO — `uv run dvc pull`. Иначе скачайте датасет
`olistbr/brazilian-ecommerce` (kagglehub) и положите `olist_{orders,customers,order_items,order_payments,products,sellers}_dataset.csv`
в `../common/data/raw/olist/` (md5 каталога — в `olist.dvc`).

### 1. Инфраструктура

```bash
docker compose up -d --build                         # MLflow на :5000
# macOS (5000 занят AirPlay): MLFLOW_HOST_PORT=5050 docker compose up -d --build
#                             export MLFLOW_TRACKING_URI=http://localhost:5050
```

MLflow UI `http://localhost:5000`, MinIO `http://localhost:9001` (`minio_admin` / `minio_password`),
Redis `localhost:6379`, Postgres `localhost:5432`.

### 2. DVC: подготовка данных

```bash
uv sync
cd dvc_pipeline
uv run dvc repro      # preprocess (common/prepare_fraud_dataset.py) -> customer_features
uv run dvc push       # данные в MinIO (s3://dvc-storage)
cd ..
```

Remote уже прописан в `.dvc/config` (`s3://dvc-storage`, endpoint `http://localhost:9000`); ключи хранятся локально:

```bash
uv run dvc remote modify --local minio access_key_id minio_admin
uv run dvc remote modify --local minio secret_access_key minio_password
```

Альтернатива из задания без DVC: `cd ../common && uv sync && uv run python prepare_fraud_dataset.py --data-dir data/raw/olist`
(без `--data-dir` скрипт ищет CSV в кэше kagglehub).

### 3. Feast

```bash
cd feature_store
uv run feast apply
# Данные исторические (2016–2018). На свежем registry materialize-incremental берёт окно
# [сейчас - ttl(90 дней), сейчас] и ничего не загрузит, поэтому первый раз — явный диапазон:
uv run feast materialize 2016-09-01T00:00:00 $(date +%Y-%m-%dT%H:%M:%S)
uv run feast materialize-incremental $(date +%Y-%m-%dT%H:%M:%S)   # дальше — инкрементально
cd ..
```

В Redis появляется 98 665 ключей (по одному на `customer_id`): `docker exec olistguard-feast-redis redis-cli dbsize`.

### 4. Optuna + MLflow

```bash
uv run python training/train_optuna.py --n-trials 10
```

- родительский run `optuna_study_master`: лучшие параметры, `best_pr_auc`, метрики на holdout
  (`test_pr_auc`, `test_roc_auc`), теги `dvc_md5_*` — версия данных из `dvc.lock`, модель `model` (Custom PyFunc);
- nested runs `trial_N`: `depth`, `learning_rate`, `l2_leaf_reg`, `val_pr_auc` (среднее по 3 фолдам), `val_roc_auc`, `fold_pr_auc` по шагам.

CV — 3-fold на всём train (заказы до 2018), финальная модель — на всём train, holdout — заказы 2018 года.

### 5. Registry + Champion

```bash
uv run python training/promote_model.py            # последний optuna_study_master
uv run python training/promote_model.py <RUN_ID>   # или конкретный run
```

### 6. Online-скоринг

```bash
uv run python serving/score_online.py --n 10
```

Берёт заказы из holdout (5 фродов + 5 обычных), feature-frame — из Redis через `get_online_features`,
проверяет его `OrderTransactionInput`, скорит `models:/OlistGuard_FraudClassifier@Champion` и формирует
`FraudPredictionResponse` (`APPROVE` < 0.3 ≤ `MANUAL_REVIEW` < 0.8 ≤ `REJECT`).

### 7. Тесты

```bash
uv run pytest tests/ -v
```

## Результаты (прогон 2026-12-17, Apple Silicon, ~1.5 мин на 10 trials)

| | |
|---|---|
| Trials (nested runs) | 10, у каждого `val_pr_auc` (3-fold CV) |
| Лучший trial | `depth=4`, `learning_rate=0.134`, `l2_leaf_reg=6.41` |
| CV PR-AUC (лучший) | **0.441** |
| Holdout 2018, PR-AUC / ROC-AUC | **0.417** / 0.894 (53 775 заказов, фрод 2.58%) |
| Потолок (оракул) на holdout | PR-AUC 0.427 / ROC-AUC 0.898 |
| Registry | `OlistGuard_FraudClassifier` v2 → `@Champion`, метрики в тегах версии |
| Feast | `feast apply` + materialize: 98 665 ключей в Redis; online-признаки = офлайн-датасет (расхождение 0) |
| Тесты | 8 passed (4 из шаблона + 4 своих) |

**Почему PR-AUC ≈ 0.42 — это потолок, а не недообучение.** Метка в `prepare_fraud_dataset.py` случайная:
`is_fraud = uniform() < fraud_prob(признаки)`. Если скорить holdout самой `fraud_prob` (идеальная модель,
знающая формулу), PR-AUC = 0.427, ROC-AUC = 0.898. Модель достигает 98% этого потолка. Неустранимая часть —
фоновый фрод 0.5% у заказов без факторов риска и заказы с факторами риска, которым выпал «не фрод».
По trials разброс маленький (0.428–0.441): зависимость простая, глубина и learning rate почти не важны.

`serving/score_online.py --n 10`: фроды с факторами риска получают 0.88–0.95, фоновые фроды неотличимы
от обычных заказов (0.02–0.17), что и ожидается при такой разметке.

## Definition of Done

- [x] **Feast (30)**: Entity `customer_id` + FeatureView `customer_order_features` (16 признаков),
  `feast apply`, materialize в Redis, чтение через `get_online_features`.
- [x] **Optuna + MLflow (40)**: родительский run + nested `trial_N` с `depth` / `learning_rate` / `l2_leaf_reg` и `val_pr_auc`;
  в родителе — `best_pr_auc`, holdout-метрики и md5 данных из DVC.
- [x] **Registry + PyFunc (30)**: модель залогирована как Custom PyFunc (`FraudPyFuncModel` + `catboost_model.cbm` + signature),
  зарегистрирована, alias `Champion`, загружается по `models:/OlistGuard_FraudClassifier@Champion`; тесты зелёные.

## Известные нюансы

- **Загрузка модели с хоста.** MLflow-сервер с S3-хранилищем отдаёт клиенту presigned URL на
  `http://minio:9000/...` — это имя внутри docker-сети, с хоста оно не резолвится, и `load_model` зависает на ретраях.
  Скрипты выставляют `MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false` (и `..._UPLOAD=false`), тогда артефакты идут через прокси
  MLflow (`--serve-artifacts`). Если грузите модель своим кодом — выставьте ту же переменную.
- Клиент MLflow в окружении новее сервера (3.18 против 3.15.1 в образе) — на протоколе это не сказывается, кроме пункта выше.
- `scale_pos_weight` смещает выход модели вверх: это скор для ранжирования, а не калиброванная вероятность.
  Пороги действий в `score_online.py` подобраны под него.
- 2 заказа из 98 665 не проходят `OrderTransactionInput` (`max_installments = 0` при `ge=1` в схеме);
  `score_online.py` такие пропускает с сообщением.
- В Registry v1 — модель, обученная на прежнем (самодельном) датасете до замены `common/`; `@Champion` указывает на v2.
