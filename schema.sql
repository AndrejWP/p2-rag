CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id text PRIMARY KEY,
    filename text NOT NULL,
    title text NOT NULL,
    revision integer NOT NULL CHECK (revision > 0),
    scope text NOT NULL,
    sha256 text NOT NULL,
    index_revision text NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id text PRIMARY KEY,
    doc_id text NOT NULL REFERENCES documents (doc_id) ON DELETE CASCADE,
    locator text NOT NULL,
    heading text NOT NULL,
    content text NOT NULL,
    embedding vector(384) NOT NULL,
    fts tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('russian'::regconfig, heading), 'A') ||
        setweight(to_tsvector('russian'::regconfig, content), 'B')
    ) STORED
);

CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks (doc_id);
CREATE INDEX IF NOT EXISTS chunks_fts_gin ON chunks USING gin (fts);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
