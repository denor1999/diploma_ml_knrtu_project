# Diploma ML Service

Локальный FastAPI-сервис прогнозирования цен на авиабилеты на горизонт до 60 дней на базе LightGBM и PostgreSQL.

```
Diploma API :8080 → FastAPI :8000 → LightGBM
FastAPI :8000 → PostgreSQL :5432   (внешняя БД, таблица public.feature_rows)
FastAPI :8000 → Ollama :11434      (чат, OpenAI-compatible)
FastAPI :8000 → RabbitMQ :5672     (очередь дообучения, не блокирует прогноз)
```

---

## Стек технологий

- Python 3.12, FastAPI, Pydantic Settings
- LightGBM (`LGBMRegressor`), NumPy, scikit-learn, joblib
- PostgreSQL (БД `vovremya_ml`, таблица `public.feature_rows`), `psycopg[binary]>=3.2.10`
- RabbitMQ 3 (`pika`), очередь `fare.observations`
- Ollama (`llama3.2:1b` по умолчанию)
- Docker, Docker Compose

---

## Установка

Нужны Docker Desktop и PostgreSQL с базой `vovremya_ml` и заполненной таблицей `public.feature_rows`.

1. Скопируйте `.env.example` в `.env` и подставьте реальные учётные данные. Compose **не стартует**, пока не заданы `RABBITMQ_DEFAULT_USER`, `RABBITMQ_DEFAULT_PASS`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`.

2. Для контейнера оставьте `POSTGRES_HOST=host.docker.internal` (хостовый Postgres с порта `5432`). Поле `DATABASE_URL` в `.env` контейнер не использует: DSN собирается из `POSTGRES_*`. Оно нужно для запуска uvicorn на хосте (`127.0.0.1`).

3. Поднимите сервисы из корня репозитория:

```shell
docker compose up -d --build
```

4. Для чата скачайте модель в контейнер Ollama (прогноз LightGBM без этого работает):

```shell
docker exec diploma-ollama ollama pull llama3.2:1b
```

---

## Запуск

```shell
docker compose up -d
```

- API: http://localhost:8000
- Docs: http://localhost:8000/docs
- Health: http://localhost:8000/health (`degraded`, если Ollama недоступна)
- RabbitMQ UI: http://localhost:15672 (логин и пароль из `.env`)

Ollama (`11434`) и RabbitMQ (`5672`, `15672`) проброшены только на `127.0.0.1`. Backend слушает `8000` на всех интерфейсах.

Модель сохраняется в volume `backend_models` (`models/pipeline.joblib`). Обучение и прогноз читают `public.feature_rows` (маршруты — те, что есть в таблице). Цель — колонка `target_price`, при `NULL` берётся `target_price_60d`. Горизонт запроса ограничивается 60 днями.

При старте API, если в таблице есть строки и файла модели ещё нет, LightGBM обучается сам. Дальше переобучение — `POST /api/v1/train` или воркер очереди, когда у online-строки появляется таргет. Перед каждым прогнозом модель **не** переобучается.

Consumer очереди уже крутится внутри API (фоновый поток). Отдельный `python -m app.workers.trainer` запускайте только без API: два процесса нельзя вешать на одну очередь.

### Локально без контейнера backend

Postgres, RabbitMQ и Ollama должны быть доступны по адресам из `.env` (`127.0.0.1`). Из каталога `backend`:

```shell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

---

## Эндпоинты

| Метод | Путь | Назначение |
| --- | --- | --- |
| GET | `/` | Краткое описание сервиса |
| GET | `/health` | Статус сервиса и доступность Ollama |
| GET | `/api/v1/capabilities` | LightGBM (`fare_forecast_60d`, цель `target_price`) и модели Ollama |
| GET | `/v1/models` | Список моделей Ollama (OpenAI-compatible) |
| POST | `/v1/chat/completions` | Чат, в том числе SSE-стрим |
| GET | `/api/v1/ml/status` | Есть ли файл модели, горизонт (`60`) и сводка по `public.feature_rows` |
| POST | `/api/v1/train` | Обучить LightGBM на `public.feature_rows` |
| POST | `/api/v1/forecast` | Прогноз для `from`, `to`, `date`. Дата `<=` сегодня — `400`, неизвестный маршрут — `404`, нет модели/БД — `503` |
| POST | `/api/v1/observations` | Поставить наблюдение в очередь (`from`, `to`, `date`, `collected_on`, `current_price`). Успех — `202`, очередь недоступна — `503` |

---

## Пример запуска

```shell
docker compose up -d --build
curl http://localhost:8000/health
curl -X POST http://localhost:8000/api/v1/train
curl -X POST http://localhost:8000/api/v1/forecast -H "Content-Type: application/json" -d "{\"from\": \"SVO\", \"to\": \"AER\", \"date\": \"2027-01-20\"}"
```
