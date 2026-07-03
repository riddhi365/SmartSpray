-- database/schema.sql
-- Defines every table Module 1 needs. Right now, that's just one table.

CREATE TABLE IF NOT EXISTS surveys (
    survey_id     TEXT PRIMARY KEY,
    capture_date  TEXT NOT NULL,
    crop          TEXT NOT NULL,
    field_size    TEXT NOT NULL,
    num_images    INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);