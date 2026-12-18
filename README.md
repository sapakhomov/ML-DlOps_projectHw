
# ML-DlOps_projectHw
Домашнее задание по ML/DlOps
# ML-пайплайн и Docker (ДЗ1, MLOps)

Индивидуальный ML-проект: данные читаются из S3 (Yandex Object Storage), обучается sklearn `Pipeline`,
модель сохраняется в `model.pkl` и отдаётся через FastAPI. Обучение и API — два Docker-контейнера,
связанные Docker Compose и общим volume.

## Задача и данные

* Данные: `s3://mlops26-course-bucket/prepared/listings.csv` (объявления/listings), endpoint `https://storage.yandexcloud.net`.
* Задача: по умолчанию **регрессия** целевого столбца `price` (имя задаётся переменной `TARGET_COLUMN`).
  Тип задачи определяется автоматически (регрессия / классификация) по цели.
* Признаки: числовые — медиана + `StandardScaler`; категориальные — заполнение пропусков + `OrdinalEncoder`;
  идентификаторы, ссылки, константные и «текстовые» столбцы (> 50 уникальных значений) отбрасываются.
* Модель: `HistGradientBoosting` (для скошенной цели — на `log1p`). Метрики: MAE, MedianAE, RMSE, R² (классификация — accuracy, F1).

## Структура

```
.
├── notebooks/
│   ├── 01_training.ipynb      # чтение из S3, split, преобразования, обучение, метрики
│   └── 02_pipeline.ipynb      # sklearn Pipeline + ColumnTransformer, model.pkl, загрузка и predict
├── src/
│   ├── data.py                # чтение CSV из S3 через boto3
│   ├── features.py            # выбор и нормализация признаков (общий для train и API)
│   ├── pipeline.py            # сборка Pipeline
│   ├── train.py               # обучающий скрипт (контейнер train)
│   └── api.py                 # FastAPI (контейнер api)
├── docker/
│   ├── Dockerfile.train
│   └── Dockerfile.api
├── compose.yaml
├── requirements-train.txt / requirements-api.txt / requirements-notebooks.txt
├── .env.example
└── .gitignore
```

## Настройка S3 (секреты не хранятся в Git)

Ключи передаются только через переменные окружения:

| Переменная | Назначение | По умолчанию |
|---|---|---|
| `AWS_ACCESS_KEY_ID` | ключ доступа (**обязательно**) | — |
| `AWS_SECRET_ACCESS_KEY` | секретный ключ (**обязательно**) | — |
| `S3_ENDPOINT_URL` | endpoint хранилища | `https://storage.yandexcloud.net` |
| `S3_BUCKET` / `S3_KEY` | бакет и ключ файла | `mlops26-course-bucket` / `prepared/listings.csv` |
| `S3_URI` | альтернатива: `s3://bucket/key` | — |
| `TARGET_COLUMN` | целевой столбец | `price` |

```bash
cp .env.example .env     # затем впишите свои ключи; .env в .gitignore
```

## Запуск в Docker (основной способ)

```bash
docker compose up --build
```

Сначала выполняется сервис `train` (читает данные из S3, обучает, пишет `model.pkl` в volume `model_data`
и завершается с кодом 0), затем стартует `api` (`depends_on: condition: service_completed_successfully`)
и загружает готовый Pipeline из того же volume. API доступен на http://localhost:8000 (документация: `/docs`).

Проверка, что обучение завершилось успешно:

```bash
docker compose ps -a        # train: Exited (0)
```

### Пример запроса

Реальный пример тела запроса (строка из тестовой выборки) отдаёт сам сервис:

```bash
curl http://localhost:8000/example
curl http://localhost:8000/schema      # список признаков и метрики
```

Предсказание (имена признаков берутся из `/schema`; пропущенные признаки заполняются автоматически):

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"bedrooms": 2, "room_type": "Entire home/apt"}}'
# {"prediction": 123.4, "task": "regression", "ignored_features": []}
```

> Имена признаков в примере ориентировочные — реальный набор столбцов зависит от `listings.csv`,
> сверяйтесь с `GET /schema` и `GET /example`.

Остановка: `docker compose down` (добавьте `-v`, чтобы удалить volume с моделью).

## Запуск ноутбуков локально

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-notebooks.txt
export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=...   # или заполнить .env
jupyter lab                                              # открыть notebooks/01_training.ipynb, затем 02
```

Ноутбуки запускаются последовательно (Restart & Run All). `02_pipeline.ipynb` сохраняет `models/model.pkl`.

## Запуск обучения без Docker
# ML-пайплайн и Docker (ДЗ1, MLOps)

Индивидуальный ML-проект: данные читаются из S3 (Yandex Object Storage), обучается sklearn `Pipeline`,
модель сохраняется в `model.pkl` и отдаётся через FastAPI. Обучение и API — два Docker-контейнера,
связанные Docker Compose и общим volume.

## Задача и данные

* Данные: `s3://mlops26-course-bucket/prepared/listings.csv` (объявления/listings), endpoint `https://storage.yandexcloud.net`.
* Задача: по умолчанию **регрессия** целевого столбца `price` (имя задаётся переменной `TARGET_COLUMN`).
  Тип задачи определяется автоматически (регрессия / классификация) по цели.
* Признаки: числовые — медиана + `StandardScaler`; категориальные — заполнение пропусков + `OrdinalEncoder`;
  идентификаторы (`listing_id`), ссылки, константные (`snapshot_date`) и «текстовые» столбцы (> 200 уникальных значений) отбрасываются;
  редкие категории (< 10 объектов) объединяются в одну.
* Модель: `HistGradientBoosting` (для скошенной цели — на `log1p`). Метрики: MAE, MedianAE, RMSE, R² (классификация — accuracy, F1).

## Структура

```
.
├── 01_read_data.ipynb         # семинар 1: чтение CSV из S3 + запасное чтение локальной копии
├── notebooks/
│   ├── 01_training.ipynb      # чтение из S3, split, преобразования, обучение, метрики
│   └── 02_pipeline.ipynb      # sklearn Pipeline + ColumnTransformer, model.pkl, загрузка и predict
├── src/
│   ├── data.py                # чтение CSV из S3 через boto3
│   ├── features.py            # выбор и нормализация признаков (общий для train и API)
│   ├── pipeline.py            # сборка Pipeline
│   ├── train.py               # обучающий скрипт (контейнер train)
│   └── api.py                 # FastAPI (контейнер api)
├── docker/
│   ├── Dockerfile.train
│   └── Dockerfile.api
├── compose.yaml
├── requirements-train.txt / requirements-api.txt / requirements-notebooks.txt
├── .env.example
├── secretkeys.py.example      # шаблон ключей для ноутбуков (реальный secretkeys.py в .gitignore)
└── .gitignore
```

## Настройка S3 (секреты не хранятся в Git)

Ключи передаются только через переменные окружения:

| Переменная | Назначение | По умолчанию |
|---|---|---|
| `AWS_ACCESS_KEY_ID` | ключ доступа (**обязательно**) | — |
| `AWS_SECRET_ACCESS_KEY` | секретный ключ (**обязательно**) | — |
| `S3_ENDPOINT_URL` | endpoint хранилища | `https://storage.yandexcloud.net` |
| `S3_BUCKET` / `S3_KEY` | бакет и ключ файла | `mlops26-course-bucket` / `prepared/listings.csv` |
| `S3_URI` | альтернатива: `s3://bucket/key` | — |
| `TARGET_COLUMN` | целевой столбец | `price` |

```bash
cp .env.example .env     # затем впишите свои ключи; .env в .gitignore
```

## Запуск в Docker (основной способ)

```bash
docker compose up --build
```

Сначала выполняется сервис `train` (читает данные из S3, обучает, пишет `model.pkl` в volume `model_data`
и завершается с кодом 0), затем стартует `api` (`depends_on: condition: service_completed_successfully`)
и загружает готовый Pipeline из того же volume. API доступен на http://localhost:8000 (документация: `/docs`).

Проверка, что обучение завершилось успешно:

```bash
docker compose ps -a        # train: Exited (0)
```

### Пример запроса

Реальный пример тела запроса (строка из тестовой выборки) отдаёт сам сервис:

```bash
curl http://localhost:8000/example
curl http://localhost:8000/schema      # список признаков и метрики
```

Предсказание (имена признаков берутся из `/schema`; пропущенные признаки заполняются автоматически):

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"bedrooms": 2, "room_type": "Entire home/apt"}}'
# {"prediction": 123.4, "task": "regression", "ignored_features": []}
```

> Имена признаков в примере ориентировочные — реальный набор столбцов зависит от `listings.csv`,
> сверяйтесь с `GET /schema` и `GET /example`.

Остановка: `docker compose down` (добавьте `-v`, чтобы удалить volume с моделью).

## Семинарский ноутбук `01_read_data.ipynb`

Читает CSV из S3 (`read_s3_csv`) и при сбое S3 переходит на локальную копию `data/train.csv` (`read_data`).

```bash
pip install boto3 pandas
cp secretkeys.py.example secretkeys.py   # впишите KEY_ID и ACCESS_KEY (файл в .gitignore)
# положите копию CSV в data/train.csv (папка data/ в .gitignore), затем выполняйте ячейки сверху вниз
```

Источник данных: `s3://mlops26-course-bucket/prepared/train.csv`. Среда запуска: Google Colab / Jupyter.

## Запуск ноутбуков локально

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-notebooks.txt
export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=...   # или создать secretkeys.py (см. выше)
jupyter lab                                              # открыть notebooks/01_training.ipynb, затем 02
```

Ноутбуки запускаются последовательно (Restart & Run All). `02_pipeline.ipynb` сохраняет `models/model.pkl`.

## Запуск обучения без Docker

```bash
pip install -r requirements-train.txt
MODEL_DIR=models python -m src.train
```

## Рабочий процесс Git

Каждая часть выполняется в отдельной ветке от актуального `main` (`feature/training`, `feature/pipeline`,
`feature/docker-batch`, `feature/docker-api` и т.д.), затем Pull Request и merge в `main`.

## ДЗ2: MLflow, тесты, CI и Streamlit

### 1. MLflow (10 баллов)

Установите зависимости и запустите ноутбук `notebooks/03_mlflow.ipynb`:

```bash
pip install -r requirements-mlflow.txt
# Перед запуском задайте AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY
jupyter lab
```

Ноутбук читает тот же `listings.csv` из S3, использует функции подготовки признаков и `build_pipeline` из `src/`, проводит два запуска с разными `max_iter` и `learning_rate`, записывает параметры, тестовые метрики и sklearn Pipeline в локальное хранилище `mlruns/`. Отдельный MLflow-сервер не требуется.

### 2. Тестирование (10 баллов)

```bash
pip install -r requirements-test.txt
pytest -q
```

Тесты используют небольшой искусственный DataFrame и временную директорию. Они не требуют S3, Docker или предварительно обученной модели.

### 3. GitHub Actions (10 баллов)

Workflow `.github/workflows/tests.yml` запускается автоматически при `push` и `pull_request`, устанавливает `requirements-test.txt` и выполняет `pytest -q`. Секреты S3 и Docker для CI не нужны.

### 4. Streamlit (10 баллов)

```bash
pip install -r requirements-streamlit.txt
streamlit run app.py
```

Загрузите один CSV для анализа либо две CSV-выборки для сравнения. Приложение ищет столбец `prediction` (также поддерживаются `predictions`, `pred`, `y_pred`); если его нет, используется первый числовой столбец. Для каждой выборки выводятся количество объектов и описательная статистика. При сравнении строятся гистограмма распределений и boxplot.

### Ветки и Pull Request для ДЗ2

Каждый компонент ДЗ2 рекомендуется оформить в отдельной ветке от актуального `main` и влить через Pull Request:
- `feature/mlflow` — `notebooks/03_mlflow.ipynb`, `requirements-mlflow.txt`;
- `feature/tests` — `tests/`, `requirements-test.txt`;
- `feature/ci` — `.github/workflows/tests.yml`;
- `feature/streamlit` — `app.py`, `requirements-streamlit.txt`.

После merge всех веток проверьте, что в `main` есть все перечисленные файлы, CI проходит успешно, а README содержит команды запуска.

```bash
pip install -r requirements-train.txt
MODEL_DIR=models python -m src.train
```

## Рабочий процесс Git

Каждая часть выполняется в отдельной ветке от актуального `main` (`feature/training`, `feature/pipeline`,
`feature/docker-batch`, `feature/docker-api` и т.д.), затем Pull Request и merge в `main`.


## ДЗ2: MLflow, тесты, CI и Streamlit

### 1. MLflow (10 баллов)

Установите зависимости и запустите ноутбук `notebooks/03_mlflow.ipynb`:

```bash
pip install -r requirements-mlflow.txt
# Перед запуском задайте AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY
jupyter lab
```

Ноутбук читает тот же `listings.csv` из S3, использует функции подготовки признаков и `build_pipeline` из `src/`, проводит два запуска с разными `max_iter` и `learning_rate`, записывает параметры, тестовые метрики и sklearn Pipeline в локальное хранилище `mlruns/`. Отдельный MLflow-сервер не требуется.

### 2. Тестирование (10 баллов)

```bash
pip install -r requirements-test.txt
pytest -q
```

Тесты используют небольшой искусственный DataFrame и временную директорию. Они не требуют S3, Docker или предварительно обученной модели.

### 3. GitHub Actions (10 баллов)

Workflow `.github/workflows/tests.yml` запускается автоматически при `push` и `pull_request`, устанавливает `requirements-test.txt` и выполняет `pytest -q`. Секреты S3 и Docker для CI не нужны.

### 4. Streamlit (10 баллов)

```bash
pip install -r requirements-streamlit.txt
streamlit run app.py
```

Загрузите один CSV для анализа либо две CSV-выборки для сравнения. Приложение ищет столбец `prediction` (также поддерживаются `predictions`, `pred`, `y_pred`); если его нет, используется первый числовой столбец. Для каждой выборки выводятся количество объектов и описательная статистика. При сравнении строятся гистограмма распределений и boxplot.

### Ветки и Pull Request для ДЗ2

Каждый компонент ДЗ2 рекомендуется оформить в отдельной ветке от актуального `main` и влить через Pull Request:
- `feature/mlflow` — `notebooks/03_mlflow.ipynb`, `requirements-mlflow.txt`;
- `feature/tests` — `tests/`, `requirements-test.txt`;
- `feature/ci` — `.github/workflows/tests.yml`;
- `feature/streamlit` — `app.py`, `requirements-streamlit.txt`.

После merge всех веток проверьте, что в `main` есть все перечисленные файлы, CI проходит успешно, а README содержит команды запуска.
ing README.md…]()


[README.md](https://github.com/user-attachments/files/36564593/README.md)

