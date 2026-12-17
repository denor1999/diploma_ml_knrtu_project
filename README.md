# Diploma ML Service

Локальный FastAPI-сервис прогнозирования цен на авиабилеты на горизонт до 60 дней на базе LightGBM и PostgreSQL.

```
Diploma API :8080 → FastAPI :8000 → LightGBM
FastAPI :8000 → PostgreSQL :5432   (на хосте, таблица public.feature_rows)
FastAPI :8000 → RabbitMQ :5672     (очередь дообучения, не блокирует прогноз)
```

Ollama зарезервирована для дальнейшей реализации ИИ-ассистента (чат, OpenAI-compatible). В текущую установку и запуск не входит: контейнер и модель поднимать не нужно.

---

## Стек технологий

- Python 3.12, FastAPI, Pydantic Settings
- LightGBM (`LGBMRegressor`), NumPy, scikit-learn, joblib
- PostgreSQL 16+ на хосте (БД `vovremya_ml`, таблица `public.feature_rows`), `psycopg[binary]>=3.2.10`
- RabbitMQ 3 (`pika`), очередь `fare.observations`
- Docker, Docker Compose
- Ollama — на перспективу, для ИИ-ассистента (сейчас не запускается)

---

## Требования

- Docker Desktop
- PostgreSQL 16+ на хосте: `localhost:5432`, база `vovremya_ml`
- корневой `.env` (копия `.env.example` с реальными учётками)

Образ Postgres Compose не поднимает.

---

## База данных

Нужен свой PostgreSQL 16+ на порту 5432. Роль, база, таблица `public.feature_rows` и демо-выборки `source = 'base'` создаются SQL ниже. `POST /api/v1/observations` пишет только `source = 'online'` и только если по маршруту уже есть `base`.

Пользователь, пароль и имя базы должны совпадать с `POSTGRES_USER`, `POSTGRES_PASSWORD` и `POSTGRES_DB` в `.env`.

### 1. Создание базы

Под суперпользователем, база `postgres` (`psql -U postgres -d postgres`). Если роль или база уже есть, команды упадут — переходите к созданию таблицы.

```sql
CREATE USER vovremya_app WITH PASSWORD 'vovremya_ml';
CREATE DATABASE vovremya_ml OWNER vovremya_app;
```

### 2. Создание таблицы

В базе `vovremya_ml` (`psql -U postgres -d vovremya_ml`):

```sql
CREATE TABLE public.feature_rows (
    source TEXT NOT NULL,
    origin TEXT NOT NULL,
    dest TEXT NOT NULL,
    departure_date DATE NOT NULL,
    collected_on DATE NOT NULL,
    days_to_departure INTEGER NOT NULL,
    current_price DOUBLE PRECISION NOT NULL,
    lag_1 DOUBLE PRECISION NOT NULL,
    lag_7 DOUBLE PRECISION NOT NULL,
    lag_14 DOUBLE PRECISION NOT NULL,
    month INTEGER NOT NULL,
    is_ru_holiday SMALLINT NOT NULL,
    days_to_holiday INTEGER NOT NULL,
    unique_airlines_window INTEGER NOT NULL,
    flights_per_day INTEGER NOT NULL,
    seat_load_proxy DOUBLE PRECISION NOT NULL,
    min_fare_gone_streak INTEGER NOT NULL,
    neighbor_prev_price DOUBLE PRECISION,
    neighbor_next_price DOUBLE PRECISION,
    neighbor_avg_diff DOUBLE PRECISION,
    horizon_days INTEGER NOT NULL,
    target_price DOUBLE PRECISION,
    target_price_7d DOUBLE PRECISION,
    target_price_60d DOUBLE PRECISION,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (source, origin, dest, departure_date, collected_on)
);

ALTER TABLE public.feature_rows OWNER TO vovremya_app;
```

### 3. Наполнение

В базе `vovremya_ml` (`psql -U postgres -d vovremya_ml`). Нужно не меньше 20 строк `base` с `target_price`, иначе обучение ответит 503. Маршруты: SVO → AER, KZN, KGD, LED.

```sql
INSERT INTO public.feature_rows (
    source, origin, dest, departure_date, collected_on,
    days_to_departure, current_price, lag_1, lag_7, lag_14,
    month, is_ru_holiday, days_to_holiday, unique_airlines_window,
    flights_per_day, seat_load_proxy, min_fare_gone_streak,
    neighbor_prev_price, neighbor_next_price, neighbor_avg_diff,
    horizon_days, target_price, target_price_7d, target_price_60d
) VALUES
    ('base', 'SVO', 'AER', '2027-01-20', '2026-11-21', 60, 8200, 8100, 8000, 7900, 1, 0, 15, 4, 12, 0.70, 0, 8150, 8300, -25, 60, 8700, 8400, 8700),
    ('base', 'SVO', 'AER', '2027-01-20', '2026-11-28', 53, 8350, 8200, 8100, 8000, 1, 0, 15, 4, 12, 0.72, 0, 8280, 8450, -15, 53, 8700, 8500, NULL),
    ('base', 'SVO', 'AER', '2027-01-27', '2026-11-21', 67, 8100, 8000, 7900, 7800, 1, 0, 15, 4, 12, 0.68, 0, 8200, 8000, 0, 60, 8600, 8300, 8600),
    ('base', 'SVO', 'AER', '2027-01-27', '2026-11-28', 60, 8250, 8100, 8000, 7900, 1, 0, 15, 4, 12, 0.70, 0, 8350, 8150, 0, 60, 8600, 8400, 8600),
    ('base', 'SVO', 'AER', '2027-02-03', '2026-11-21', 74, 8000, 7900, 7800, 7700, 2, 0, 15, 4, 12, 0.66, 0, 8100, 7900, 0, 60, 8500, 8200, 8500),
    ('base', 'SVO', 'AER', '2027-02-03', '2026-11-28', 67, 8150, 8000, 7900, 7800, 2, 0, 15, 4, 12, 0.68, 0, 8250, 8050, 0, 60, 8500, 8300, 8500),
    ('base', 'SVO', 'KZN', '2027-01-20', '2026-11-21', 60, 4500, 4450, 4400, 4350, 1, 0, 15, 3, 10, 0.65, 0, 4480, 4600, -40, 60, 4800, 4600, 4800),
    ('base', 'SVO', 'KZN', '2027-01-20', '2026-11-28', 53, 4600, 4500, 4450, 4400, 1, 0, 15, 3, 10, 0.67, 0, 4550, 4700, -25, 53, 4800, 4700, NULL),
    ('base', 'SVO', 'KZN', '2027-01-27', '2026-11-21', 67, 4400, 4350, 4300, 4250, 1, 0, 15, 3, 10, 0.63, 0, 4500, 4300, 0, 60, 4700, 4500, 4700),
    ('base', 'SVO', 'KZN', '2027-01-27', '2026-11-28', 60, 4500, 4400, 4350, 4300, 1, 0, 15, 3, 10, 0.65, 0, 4600, 4400, 0, 60, 4700, 4600, 4700),
    ('base', 'SVO', 'KZN', '2027-02-03', '2026-11-21', 74, 4300, 4250, 4200, 4150, 2, 0, 15, 3, 10, 0.62, 0, 4400, 4200, 0, 60, 4600, 4400, 4600),
    ('base', 'SVO', 'KZN', '2027-02-03', '2026-11-28', 67, 4400, 4300, 4250, 4200, 2, 0, 15, 3, 10, 0.64, 0, 4500, 4300, 0, 60, 4600, 4500, 4600),
    ('base', 'SVO', 'KGD', '2027-01-20', '2026-11-21', 60, 6100, 6050, 6000, 5950, 1, 0, 15, 3, 8, 0.64, 0, 6080, 6200, -40, 60, 6500, 6300, 6500),
    ('base', 'SVO', 'KGD', '2027-01-20', '2026-11-28', 53, 6200, 6100, 6050, 6000, 1, 0, 15, 3, 8, 0.66, 0, 6150, 6300, -25, 53, 6500, 6400, NULL),
    ('base', 'SVO', 'KGD', '2027-01-27', '2026-11-21', 67, 6000, 5950, 5900, 5850, 1, 0, 15, 3, 8, 0.62, 0, 6100, 5900, 0, 60, 6400, 6200, 6400),
    ('base', 'SVO', 'KGD', '2027-01-27', '2026-11-28', 60, 6100, 6000, 5950, 5900, 1, 0, 15, 3, 8, 0.64, 0, 6200, 6000, 0, 60, 6400, 6300, 6400),
    ('base', 'SVO', 'KGD', '2027-02-03', '2026-11-21', 74, 5900, 5850, 5800, 5750, 2, 0, 15, 3, 8, 0.60, 0, 6000, 5800, 0, 60, 6300, 6100, 6300),
    ('base', 'SVO', 'KGD', '2027-02-03', '2026-11-28', 67, 6000, 5900, 5850, 5800, 2, 0, 15, 3, 8, 0.62, 0, 6100, 5900, 0, 60, 6300, 6200, 6300),
    ('base', 'SVO', 'LED', '2027-01-20', '2026-11-21', 60, 4300, 4250, 4200, 4150, 1, 0, 15, 5, 16, 0.72, 0, 4280, 4400, -40, 60, 4600, 4400, 4600),
    ('base', 'SVO', 'LED', '2027-01-20', '2026-11-28', 53, 4400, 4300, 4250, 4200, 1, 0, 15, 5, 16, 0.74, 0, 4350, 4500, -25, 53, 4600, 4500, NULL),
    ('base', 'SVO', 'LED', '2027-01-27', '2026-11-21', 67, 4200, 4150, 4100, 4050, 1, 0, 15, 5, 16, 0.70, 0, 4300, 4100, 0, 60, 4500, 4300, 4500),
    ('base', 'SVO', 'LED', '2027-01-27', '2026-11-28', 60, 4300, 4200, 4150, 4100, 1, 0, 15, 5, 16, 0.72, 0, 4400, 4200, 0, 60, 4500, 4400, 4500),
    ('base', 'SVO', 'LED', '2027-02-03', '2026-11-21', 74, 4100, 4050, 4000, 3950, 2, 0, 15, 5, 16, 0.68, 0, 4200, 4000, 0, 60, 4400, 4200, 4400),
    ('base', 'SVO', 'LED', '2027-02-03', '2026-11-28', 67, 4200, 4100, 4050, 4000, 2, 0, 15, 5, 16, 0.70, 0, 4300, 4100, 0, 60, 4400, 4300, 4400);
```

Проверка:

```powershell
psql "postgresql://vovremya_app:vovremya_ml@localhost:5432/vovremya_ml" -c "SELECT source, origin, dest, COUNT(*) FROM public.feature_rows GROUP BY 1, 2, 3 ORDER BY 1, 2, 3;"
```

Контейнер бэкенда ходит на хост через `host.docker.internal` (`POSTGRES_HOST` в `.env`). Postgres часто видит это соединение не с `127.0.0.1`. Иначе бэкенд стартует, но до базы не доходит.

- В `postgresql.conf`: `listen_addresses` включает адрес, на котором сервер принимает TCP (для локального стенда обычно `localhost` или `*`).
- В `pg_hba.conf` есть строка на базу `vovremya_ml` и пользователя `vovremya_app` не только для loopback, например `host vovremya_ml vovremya_app 0.0.0.0/0 scram-sha-256`. На своём компьютере правило можно сузить до подсети Docker.

После правки перезапустите службу PostgreSQL.

Поле `DATABASE_URL` в `.env` контейнер не использует: DSN собирается из `POSTGRES_*`. Для контейнера оставьте `POSTGRES_HOST=host.docker.internal`.

---

## Запуск в Docker

1. Поставьте PostgreSQL на хост и выполните SQL из раздела «База данных»: база, таблица, затем наполнение.
2. Скопируйте `.env.example` в `.env` и подставьте учётные данные. Compose **не стартует**, пока не заданы `RABBITMQ_DEFAULT_USER`, `RABBITMQ_DEFAULT_PASS`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`.
3. Из корня репозитория:

```powershell
docker compose up -d --build
```

Остановка: `docker compose down`. Если раньше поднимали контейнер Postgres из этого репозитория, уберите его: `docker compose down --remove-orphans`.

- API: http://localhost:8000
- Docs: http://localhost:8000/docs
- Health: http://localhost:8000/health
- RabbitMQ UI: http://localhost:15672 (логин и пароль из `.env`)

RabbitMQ (`5672`, `15672`) проброшен только на `127.0.0.1`. Backend слушает `8000` на всех интерфейсах.

Модель сохраняется в volume `backend_models` (`models/pipeline.joblib`). Обучение и прогноз читают `public.feature_rows` (маршруты — те, что есть в таблице). Цель — колонка `target_price`, при `NULL` берётся `target_price_60d`. Горизонт запроса ограничивается 60 днями.

После наполнения в таблице 24 строки `base` — этого хватает для `POST /api/v1/train`. При старте API, если файла модели ещё нет, LightGBM обучается сам. Перед каждым прогнозом модель **не** переобучается.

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
| POST | `/api/v1/observations` | Поставить наблюдение в очередь (`from`, `to`, `date`, `collected_on`, `current_price`). Успех постановки — `202`, очередь недоступна — `503`. В БД попадёт только если по маршруту уже есть `source = 'base'` |

Эндпоинты чата (`/v1/models`, `/v1/chat/completions`) и проверка Ollama в `/health` оставлены как задел под ИИ-ассистента; для прогноза цен они не нужны.

---

## Пример запуска

```powershell
docker compose up -d --build
curl http://localhost:8000/health
curl -X POST http://localhost:8000/api/v1/train
curl -X POST http://localhost:8000/api/v1/forecast -H "Content-Type: application/json" -d "{\"from\": \"SVO\", \"to\": \"AER\", \"date\": \"2027-01-20\"}"
```
