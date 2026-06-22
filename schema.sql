-- Schema cho local-rag-app (PostgreSQL + pgvector)
-- Chạy: psql "$DATABASE_URL" -f schema.sql

-- 1. Bật extension pgvector (cần image postgres có pgvector, vd pgvector/pgvector:pg16)
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Bảng lưu tài liệu + embedding (all-MiniLM-L6-v2 = 384 chiều)
CREATE TABLE IF NOT EXISTS local_documents (
    id          SERIAL PRIMARY KEY,
    filename    TEXT NOT NULL,
    content     TEXT,
    embedding   vector(384),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 3. Index ANN cho tìm kiếm tương đồng (cosine). Tạo sau khi có dữ liệu cũng được.
CREATE INDEX IF NOT EXISTS local_documents_embedding_idx
    ON local_documents
    USING hnsw (embedding vector_cosine_ops);
