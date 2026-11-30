-- One row per chunk of law text: the text, its metadata, its vector (search by
-- meaning) and its keyword index (search by exact words), all in one table.

-- Also created by sql/init for Docker; repeated here so a managed Postgres
-- (e.g. Azure Flexible Server) gets it from the same migration run.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE chunks (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    law           text   NOT NULL CHECK (law IN ('BNS', 'BNSS', 'BSA')),
    section       int    NOT NULL CHECK (section > 0),
    chunk_no      int    NOT NULL DEFAULT 0,
    title         text   NOT NULL,
    chapter       text   NOT NULL DEFAULT '',
    chapter_name  text   NOT NULL DEFAULT '',
    heading       text   NOT NULL DEFAULT '',
    page          int,
    old_sections  text[] NOT NULL DEFAULT '{}',   -- e.g. {'IPC 302'}
    content       text   NOT NULL,                -- shown to users, given to the LLM
    search_text   text   NOT NULL,                -- contextual header + content: embedded
    content_hash  text   NOT NULL,                -- re-runs skip unchanged chunks
    -- halfvec: half-precision floats. Half the storage, same recall in practice, and
    -- HNSW indexes cap full-precision vectors at 2,000 dims (halfvec allows 4,000).
    embedding     halfvec(2048) NOT NULL,
    -- Weighted keyword index, maintained by Postgres itself so it can't drift:
    -- title (A) > heading and chapter (B) > body text (C).
    tsv tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', title), 'A') ||
        setweight(to_tsvector('english', heading || ' ' || chapter_name), 'B') ||
        setweight(to_tsvector('english', content), 'C')
    ) STORED,
    loaded_at     timestamptz NOT NULL DEFAULT now(),
    UNIQUE (law, section, chunk_no)               -- makes loading idempotent
);

CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding halfvec_cosine_ops);
CREATE INDEX chunks_tsv_gin        ON chunks USING gin (tsv);
CREATE INDEX chunks_old_gin        ON chunks USING gin (old_sections);
