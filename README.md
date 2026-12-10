# Diploma ML Service

Локальный FastAPI-бэкенд, LightGBM и простая страница-заглушка в Docker.

```
Browser → Frontend :3000
Diploma API :8080 → FastAPI :8000 → LightGBM
FastAPI :8000 → Ollama :11434   (чат, если понадобится позже)
```

## Требования

- Docker Desktop

## Запуск

```powershell
docker compose up -d --build
```

- Интерфейс: http://localhost:3000
- API docs: http://localhost:8000/docs
- Health: http://localhost:8000/health

Обученная LightGBM-модель сохраняется в volume `backend_models`. Обучение читает `backend/data/feature_rows.csv`: история тарифов SVO → AER, KZN, KGD, LED, цель — цена через 7 дней.

Локальный запуск без контейнера бэкенда: `copy .env.example .env`, затем в `backend` — venv, `pip install -r requirements.txt` и `uvicorn app.main:app --reload --host 0.0.0.0 --port 8000`. Страницу можно открыть как `frontend/index.html` или через `docker compose up frontend`.

## API

| Метод | Путь | Назначение |
| --- | --- | --- |
| GET | `/health` | Статус сервиса и доступность Ollama |
| GET | `/api/v1/capabilities` | Сводный список: LightGBM + модели Ollama |
| GET | `/v1/models` | Список моделей Ollama (OpenAI-compatible) |
| POST | `/v1/chat/completions` | Чат, в том числе SSE-стрим |
| GET | `/api/v1/ml/status` | Есть ли обученный файл LightGBM и таблица тарифов |
| POST | `/api/v1/train` | Обучить LightGBM на `data/feature_rows.csv` |
| POST | `/api/v1/forecast` | Прогноз цены через 7 дней для `from`, `to`, `date` |

Пример обучения и прогноза:

```powershell
curl -X POST http://localhost:8000/api/v1/train
curl -X POST http://localhost:8000/api/v1/forecast -H "Content-Type: application/json" -d "{\"from\": \"SVO\", \"to\": \"AER\", \"date\": \"2026-11-24\"}"
```

Ответ `/api/v1/forecast` совпадает с котировкой Spring: текущая цена, ожидаемая через 7 дней, интервал, рекомендация `buy` или `wait`, вклад факторов и ряды для графика. Если модели ещё нет, сервис обучает её при старте. Сервис «вовремя» ходит сюда с `APP_ML_BASE_URL` (локально `http://localhost:8000`, из контейнера — `http://host.docker.internal:8000`).
