# Diploma ML Service

Локальный FastAPI-бэкенд, LightGBM и простая страница-заглушка в Docker.

```
Browser → Frontend :3000
Browser → FastAPI :8000 → LightGBM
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

Обученная LightGBM-модель сохраняется в volume `backend_models`.

Локальный запуск без контейнера бэкенда: `copy .env.example .env`, затем в `backend` — venv, `pip install -r requirements.txt` и `uvicorn app.main:app --reload --host 0.0.0.0 --port 8000`. Страницу можно открыть как `frontend/index.html` или через `docker compose up frontend`.

## API

| Метод | Путь | Назначение |
| --- | --- | --- |
| GET | `/health` | Статус сервиса и доступность Ollama |
| GET | `/v1/models` | Список моделей Ollama (OpenAI-compatible) |
| POST | `/v1/chat/completions` | Чат, в том числе SSE-стрим |
| GET | `/api/v1/ml/status` | Есть ли обученный файл LightGBM |
| POST | `/api/v1/train` | Обучить LightGBM на синтетике |
| POST | `/api/v1/predict` | Классификация; строка из 4 чисел `x1..x4` |

Пример обучения и предсказания:

```powershell
curl -X POST http://localhost:8000/api/v1/train
curl -X POST http://localhost:8000/api/v1/predict -H "Content-Type: application/json" -d "{\"features\": [[0.2, -0.1, 0.4, 0.0]]}"
```

Датасет диплома сюда ещё не подключён: `train` учит LightGBM на синтетике из четырёх признаков и считает точность на отложенных 25% строк. На главной странице пока только приветственная заглушка.
