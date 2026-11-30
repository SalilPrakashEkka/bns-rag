-- Runs once, when the container starts on an empty volume.
-- Extensions only. Tables and indexes go in your own schema file (Phase 2.3),
-- so you choose the embedding dimension and the tsvector weights yourself.
CREATE EXTENSION IF NOT EXISTS vector;
