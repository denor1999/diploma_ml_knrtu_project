# Diploma ML Service

Локальный FastAPI-сервис прогнозирования цен на авиабилеты на 60 дней вперёд на базе LightGBM и PostgreSQL.

```
Diploma API :8080 → FastAPI :8000 → LightGBM
FastAPI :8000 → PostgreSQL :5432   (таблица public.feature_rows)
FastAPI :8000 → Ollama :11434      (чат, если понадобится позже)
FastAPI :8000 → RabbitMQ :5672     (дообучение, не блокирует прогноз)
```

---

## Стек технологий

- Python 3.12, FastAPI, Pydantic Settings
- LightGBM (`LGBMRegressor`), NumPy, scikit-learn, joblib
- PostgreSQL (`vovremya_ml`, таблица `public.feature_rows`), `psycopg[binary]==3.2.10`
- RabbitMQ 3 (`pika`), очередь `fare.observations`
- Ollama
- Docker, Docker Compose

---

## Установка контейнера

- Docker Desktop

```shell
docker compose up -d --build
```

При первичной загрузке данных из `backend/data/feature_rows.csv` в таблицу `public.feature_rows` выполните из каталога `backend`:

```shell
python scripts/load_feature_rows.py
```

---

## Запуск

```shell
docker compose up -d
```

- API docs: http://localhost:8000/docs
- Health: http://localhost:8000/health
- RabbitMQ: http://localhost:15672

Обученная LightGBM-модель сохраняется в volume `backend_models` (`models/pipeline.joblib`). Обучение и прогноз читают таблицу `public.feature_rows`: история тарифов SVO → AER, KZN, KGD, LED, цель — цена через 60 дней (`target_price_60d` с откатом на `target_price_7d`). При изменении данных в `public.feature_rows` модель автоматически переобучается перед прогнозом.

Локальный запуск без контейнера бэкенда: в `backend` — venv, `pip install -r requirements.txt` и `uvicorn app.main:app --reload --host 0.0.0.0 --port 8000`. Отдельный воркер: `python -m app.workers.trainer` из каталога `backend`. Не запускайте его вместе с API: оба читают одну очередь.

---

## Эндпоинты

| Метод | Путь | Назначение |
| --- | --- | --- |
| GET | `/health` | Статус сервиса и доступность Ollama |
| GET | `/api/v1/capabilities` | Сводный список: LightGBM (`fare_forecast_60d`, `target_price_60d`) + модели Ollama |
| GET | `/v1/models` | Список моделей Ollama (OpenAI-compatible) |
| POST | `/v1/chat/completions` | Чат, в том числе SSE-стрим |
| GET | `/api/v1/ml/status` | Есть ли обученный файл LightGBM, горизонт (`60`) и сводка по `public.feature_rows` |
| POST | `/api/v1/train` | Обучить LightGBM на данных из `public.feature_rows` |
| POST | `/api/v1/forecast` | Прогноз цены через 60 дней для `from`, `to`, `date` (даты `<=` текущей отклоняются с HTTP `400`) |
| POST | `/api/v1/observations` | Поставить новую цену в очередь дообучения (`202`) |

---

## Пример запуска

```shell
docker compose up -d --build
curl -X POST http://localhost:8000/api/v1/train
curl -X POST http://localhost:8000/api/v1/forecast -H "Content-Type: application/json" -d "{\"from\": \"SVO\", \"to\": \"AER\", \"date\": \"2027-01-20\"}"
```
