-- MatBench Lite database

CREATE TABLE IF NOT EXISTS materials (
    id        SERIAL PRIMARY KEY,
    property  TEXT NOT NULL,
    formula   TEXT NOT NULL,
    comp_key  TEXT NOT NULL,              -- normalised composition, used for lookup
    value     DOUBLE PRECISION NOT NULL,  -- eV, eV/atom, GPa, or 0/1 class
    split     TEXT NOT NULL               -- training / validation / test
);
CREATE INDEX IF NOT EXISTS materials_lookup ON materials (property, comp_key);

CREATE TABLE IF NOT EXISTS model_scores (
    property         TEXT NOT NULL,
    model_key        TEXT NOT NULL,
    model_name       TEXT NOT NULL,
    kind             TEXT NOT NULL,        -- ML or LLM
    mae              DOUBLE PRECISION,
    rmse             DOUBLE PRECISION,
    r2               DOUBLE PRECISION,
    mad_mae          DOUBLE PRECISION,
    roc_auc          DOUBLE PRECISION,
    accuracy         DOUBLE PRECISION,
    invalid_pct      DOUBLE PRECISION,
    train_s          DOUBLE PRECISION,
    infer_s_per_1000 DOUBLE PRECISION,
    size_mb          DOUBLE PRECISION,
    ram_mb           DOUBLE PRECISION,     -- extra RAM while training (ML)
    vram_mb          DOUBLE PRECISION,     -- peak GPU memory (LLM)
    params_m         DOUBLE PRECISION,     -- parameters in millions (LLM)
    n_test           INTEGER,
    hardware         TEXT,
    PRIMARY KEY (property, model_key)
);

ALTER TABLE model_scores ADD COLUMN IF NOT EXISTS roc_auc DOUBLE PRECISION;
ALTER TABLE model_scores ADD COLUMN IF NOT EXISTS accuracy DOUBLE PRECISION;
ALTER TABLE model_scores ADD COLUMN IF NOT EXISTS invalid_pct DOUBLE PRECISION;

DROP TABLE IF EXISTS paper_scores;
CREATE TABLE paper_scores (
    property   TEXT NOT NULL,
    modality   TEXT NOT NULL,
    model_name TEXT NOT NULL,
    mad_mae    DOUBLE PRECISION,
    mae        DOUBLE PRECISION,
    roc_auc    DOUBLE PRECISION,
    note       TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (property, modality, model_name)
);

CREATE TABLE IF NOT EXISTS predictions (
    id         SERIAL PRIMARY KEY,
    formula    TEXT NOT NULL,
    property   TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS prediction_results (
    id            SERIAL PRIMARY KEY,
    prediction_id INTEGER NOT NULL REFERENCES predictions (id) ON DELETE CASCADE,
    model_name    TEXT NOT NULL,
    value         DOUBLE PRECISION,
    note          TEXT NOT NULL DEFAULT '',
    raw_reply     TEXT NOT NULL DEFAULT ''
);

ALTER TABLE prediction_results ADD COLUMN IF NOT EXISTS raw_reply TEXT NOT NULL DEFAULT '';
