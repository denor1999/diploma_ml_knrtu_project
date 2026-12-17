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

### Установка PostgreSQL (Windows)

1. Скачайте установщик PostgreSQL 16+ с [postgresql.org](https://www.postgresql.org/download/windows/) (EDB) или `winget install PostgreSQL.PostgreSQL.16`.
2. В мастере оставьте порт **5432**, задайте пароль суперпользователя `postgres` и отметьте Command Line Tools (`psql`).
3. Служба `postgresql-x64-16` должна быть запущена:

```powershell
psql -U postgres -c "SELECT version();"
```

### 1. Роль и база

Под суперпользователем, база `postgres` (`psql -U postgres -d postgres`):

```sql
CREATE USER vovremya_app WITH PASSWORD 'vovremya_ml';
CREATE DATABASE vovremya_ml OWNER vovremya_app;
```

Если роль или база уже есть, команды упадут — это нормально, переходите к шагу 2.

### 2. Таблица и наполнение

Подключитесь к `vovremya_ml` (`psql -U postgres -d vovremya_ml`) и выполните SQL ниже. Он создаёт `public.feature_rows` и заполняет `source = 'base'` по маршрутам SVO → AER, KZN, KGD, LED (даты от `CURRENT_DATE`). Повторный запуск заменяет только `base`.

```sql
CREATE TABLE IF NOT EXISTS public.feature_rows (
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
    CONSTRAINT feature_rows_pkey PRIMARY KEY (source, origin, dest, departure_date, collected_on)
);

CREATE INDEX IF NOT EXISTS feature_rows_origin_dest_idx
    ON public.feature_rows (origin, dest);

ALTER TABLE public.feature_rows OWNER TO vovremya_app;
GRANT ALL ON TABLE public.feature_rows TO vovremya_app;

DELETE FROM public.feature_rows WHERE source = 'base';

INSERT INTO public.feature_rows (
    source, origin, dest, departure_date, collected_on,
    days_to_departure, current_price, lag_1, lag_7, lag_14,
    month, is_ru_holiday, days_to_holiday, unique_airlines_window,
    flights_per_day, seat_load_proxy, min_fare_gone_streak,
    neighbor_prev_price, neighbor_next_price, neighbor_avg_diff,
    horizon_days, target_price, target_price_7d, target_price_60d,
    updated_at
)
SELECT
    'base',
    origin,
    dest,
    departure_date,
    collected_on,
    days_to_departure,
    current_price,
    COALESCE(LAG(current_price, 1) OVER w_dep, current_price),
    COALESCE(LAG(current_price, 7) OVER w_dep, current_price),
    COALESCE(LAG(current_price, 14) OVER w_dep, current_price),
    EXTRACT(MONTH FROM departure_date)::INTEGER,
    0,
    15,
    unique_airlines_window,
    flights_per_day,
    seat_load_proxy,
    0,
    COALESCE(LAG(current_price) OVER w_snap, current_price),
    COALESCE(LEAD(current_price) OVER w_snap, current_price),
    current_price - (
        COALESCE(LAG(current_price) OVER w_snap, current_price)
        + COALESCE(LEAD(current_price) OVER w_snap, current_price)
    ) / 2.0,
    horizon_days,
    ROUND(current_price * (1.0 + horizon_days * 0.002)),
    ROUND(current_price * 1.03),
    CASE
        WHEN horizon_days = 60 THEN ROUND(current_price * 1.08)
        ELSE NULL
    END,
    now()
FROM (
    SELECT
        origin,
        dest,
        departure_date,
        collected_on,
        days_to_departure,
        GREATEST(1, LEAST(60, days_to_departure)) AS horizon_days,
        unique_airlines_window,
        flights_per_day,
        0.55 + LEAST(days_to_departure, 60) / 200.0 AS seat_load_proxy,
        (
            base_price
            + (60 - LEAST(days_to_departure, 60)) * 18
            + CASE EXTRACT(DOW FROM departure_date)::INTEGER
                WHEN 5 THEN 400
                WHEN 6 THEN 500
                WHEN 0 THEN 250
                ELSE 0
              END
            + CASE WHEN EXTRACT(MONTH FROM departure_date)::INTEGER IN (1, 5, 6, 7, 8, 12)
                THEN 600 ELSE 0 END
        )::DOUBLE PRECISION AS current_price
    FROM (
        SELECT
            r.origin,
            r.dest,
            r.base_price,
            r.unique_airlines_window,
            r.flights_per_day,
            d::date AS departure_date,
            c::date AS collected_on,
            (d::date - c::date) AS days_to_departure
        FROM (
            VALUES
                ('SVO', 'AER', 8200, 4, 12),
                ('SVO', 'KZN', 4500, 3, 10),
                ('SVO', 'KGD', 6100, 3, 8),
                ('SVO', 'LED', 4300, 5, 16)
        ) AS r(origin, dest, base_price, unique_airlines_window, flights_per_day)
        CROSS JOIN generate_series(CURRENT_DATE + 7, CURRENT_DATE + 70, INTERVAL '7 days') AS d
        CROSS JOIN generate_series(CURRENT_DATE - 35, CURRENT_DATE - 5, INTERVAL '1 day') AS c
        WHERE c::date < d::date
    ) AS grid
) AS priced
WINDOW
    w_dep AS (PARTITION BY origin, dest, departure_date ORDER BY collected_on),
    w_snap AS (PARTITION BY origin, dest, collected_on ORDER BY departure_date);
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

1. Поставьте PostgreSQL на хост, создайте базу `vovremya_ml` и выполните SQL из раздела «База данных».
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

После SQL из раздела «База данных» в таблице есть `base`-строки (не меньше 20 с `target_price` — иначе `POST /api/v1/train` отвечает 503). При старте API, если файла модели ещё нет, LightGBM обучается сам. Перед каждым прогнозом модель **не** переобучается.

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
