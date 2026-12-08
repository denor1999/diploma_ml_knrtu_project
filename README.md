# Diploma ML Service

Локальный FastAPI-бэкенд, Ollama и Open WebUI в Docker.

```
Browser → Open WebUI :3000 → FastAPI :8000 → Ollama :11434
                              FastAPI :8000 → LightGBM
```

## Требования

- Docker Desktop

## Запуск

```powershell
docker compose up -d --build
docker exec diploma-ollama ollama pull llama3.2:1b
```

- Open WebUI: http://localhost:3000 (чат идёт в FastAPI по `http://backend:8000/v1`)
- API docs: http://localhost:8000/docs
- Health: http://localhost:8000/health

Обученная LightGBM-модель сохраняется в volume `backend_models`.

Локальный запуск без контейнера бэкенда: `copy .env.example .env`, затем в `backend` — venv, `pip install -r requirements.txt` и `uvicorn app.main:app --reload --host 0.0.0.0 --port 8000`. В этом режиме в `.env` оставьте `OLLAMA_BASE_URL=http://127.0.0.1:11434`, а в compose для Open WebUI верните `OPENAI_API_BASE_URL=http://host.docker.internal:8000/v1`.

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

Датасет диплома сюда ещё не подключён: `train` учит LightGBM на синтетике из четырёх признаков и считает точность на отложенных 25% строк.
