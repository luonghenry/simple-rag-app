# local-rag-app

App RAG cục bộ: tải tài liệu (PDF / HTML / Excel) → chuyển Markdown → tạo embedding (SentenceTransformer `all-MiniLM-L6-v2`, 384 chiều, chạy offline) → lưu vào **PostgreSQL + pgvector**. Giao diện Streamlit. Quản lý dependency bằng **Poetry**, deploy lên **Coolify**.

## Kiến trúc

```
Streamlit UI → đọc file → Markdown → SentenceTransformer (384-dim) → psycopg2 + pgvector → PostgreSQL
```

## Database

Cần PostgreSQL có extension **pgvector**. Tạo schema:

```bash
psql "$DATABASE_URL" -f schema.sql
```

Bảng `local_documents(id, filename, content, embedding vector(384), created_at)`.

## Chạy local (dev)

```bash
poetry install
poetry run streamlit run app.py
```

Cấu hình DB qua biến môi trường (mặc định localhost):
`PGHOST`, `PGDATABASE`, `PGUSER`, `PGPASSWORD`, `PGPORT`.

## Deploy Coolify

(các bước sau) — app Streamlit + Postgres(pgvector) service trên Coolify.
