-- Answers to repeated questions, keyed by a hash of the normalised question plus
-- the model and prompt version, so changing either invalidates old answers.
CREATE TABLE answer_cache (
    key         text PRIMARY KEY,
    question    text  NOT NULL,
    response    jsonb NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now(),
    hits        int NOT NULL DEFAULT 0
);
