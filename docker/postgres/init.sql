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
