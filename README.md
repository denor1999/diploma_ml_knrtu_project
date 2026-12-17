# Diploma ML Service

Локальный FastAPI-сервис прогнозирования цен на авиабилеты на горизонт до 60 дней на базе LightGBM и PostgreSQL.

```
Diploma API :8080 → FastAPI :8000 → LightGBM
FastAPI :8000 → PostgreSQL :5432   (контейнер diploma-postgres, таблица public.feature_rows)
FastAPI :8000 → RabbitMQ :5672     (очередь дообучения, не блокирует прогноз)
```

Ollama зарезервирована для дальнейшей реализации ИИ-ассистента (чат, OpenAI-compatible). В текущую установку и запуск не входит: контейнер и модель поднимать не нужно.

---

## Стек технологий

- Python 3.12, FastAPI, Pydantic Settings
- LightGBM (`LGBMRegressor`), NumPy, scikit-learn, joblib
- PostgreSQL 16 (БД `vovremya_ml`, таблица `public.feature_rows`), `psycopg[binary]>=3.2.10`
- RabbitMQ 3 (`pika`), очередь `fare.observations`
- Docker, Docker Compose
- Ollama — на перспективу, для ИИ-ассистента (сейчас не запускается)

---

## Требования

- Docker Desktop
- корневой `.env` (копия `.env.example` с реальными учётками)

Отдельный PostgreSQL на хосте не нужен. Compose поднимает Postgres 16, создаёт базу `POSTGRES_DB` и роль `POSTGRES_USER`, затем выполняет `docker/postgres/init.sql` (таблица `public.feature_rows`). Скрипт срабатывает только на пустом volume.

---

## Запуск в Docker

1. Скопируйте `.env.example` в `.env` и подставьте учётные данные. Compose **не стартует**, пока не заданы `RABBITMQ_DEFAULT_USER`, `RABBITMQ_DEFAULT_PASS`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`.

2. Из корня репозитория:

```powershell
docker compose up -d --build
```

Остановка: `docker compose down`. Данные Postgres остаются в volume `postgres_data`. Полный сброс базы: `docker compose down -v`.

- API: http://localhost:8000
- Docs: http://localhost:8000/docs
- Health: http://localhost:8000/health
- RabbitMQ UI: http://localhost:15672 (логин и пароль из `.env`)
- PostgreSQL: `127.0.0.1:5432` (логин, пароль и имя базы из `.env`)

RabbitMQ (`5672`, `15672`) и Postgres (`5432`) проброшены только на `127.0.0.1`. Backend слушает `8000` на всех интерфейсах. Порт `5432` на хосте должен быть свободен.

Контейнер бэкенда ходит в Postgres по имени сервиса `postgres` (Compose задаёт `DATABASE_URL` и перекрывает хостовые адреса из `.env`).

Модель сохраняется в volume `backend_models` (`models/pipeline.joblib`). Обучение и прогноз читают `public.feature_rows` (маршруты — те, что есть в таблице). Цель — колонка `target_price`, при `NULL` берётся `target_price_60d`. Горизонт запроса ограничивается 60 днями.

После первого старта таблица пустая: сида нет. Пока строк нет, `POST /api/v1/train` и прогноз отвечают 503. Строки появляются через `POST /api/v1/observations` (очередь дообучения). При старте API, если в таблице уже есть данные и файла модели ещё нет, LightGBM обучается сам. Перед каждым прогнозом модель **не** переобучается.

Consumer очереди уже крутится внутри API (фоновый поток). Отдельный воркер на ту же очередь не запускайте.

---

## Эндпоинты

| Метод | Путь | Назначение |
| --- | --- | --- |
| GET | `/` | Краткое описание сервиса |
| GET | `/health` | Статус сервиса |
| GET | `/api/v1/capabilities` | LightGBM (`fare_forecast_60d`, цель `target_price`) |
| GET | `/api/v1/ml/status` | Есть ли файл модели, горизонт (`60`) и сводка по `public.feature_rows` |
| POST | `/api/v1/train` | Обучить LightGBM на `public.feature_rows` |
| POST | `/api/v1/forecast` | Прогноз для `from`, `to`, `date`. Дата `<=` сегодня — `400`, неизвестный маршрут — `404`, нет модели/БД — `503` |
| POST | `/api/v1/observations` | Поставить наблюдение в очередь (`from`, `to`, `date`, `collected_on`, `current_price`). Успех — `202`, очередь недоступна — `503` |

Эндпоинты чата (`/v1/models`, `/v1/chat/completions`) и проверка Ollama в `/health` оставлены как задел под ИИ-ассистента; для прогноза цен они не нужны.

---

## Пример запуска

```powershell
docker compose up -d --build
curl http://localhost:8000/health
curl -X POST http://localhost:8000/api/v1/train
curl -X POST http://localhost:8000/api/v1/forecast -H "Content-Type: application/json" -d "{\"from\": \"SVO\", \"to\": \"AER\", \"date\": \"2027-01-20\"}"
```
