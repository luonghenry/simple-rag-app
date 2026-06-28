# CLAUDE.md

Guidance cho Claude Code khi làm việc trong repo này.

## What this is

**Local RAG — kho tài liệu cá nhân kiểu NotebookLM**, chạy bằng Streamlit. Nhiều notebook
độc lập; mỗi notebook: upload PDF → chunk → embed (local, offline) → ChromaDB; chat hỏi đáp
RAG có **trích nguồn** + **nhớ lịch sử** (SQLite). LLM gọi qua endpoint OpenAI-compatible:
**Gemini API** (mặc định) hoặc **LM Studio** (local).

> Repo này trước đây có 2 app (1 app ingest-only pgvector + 1 app NotebookLM clone trong
> `streamlit/`). Đã **gộp thành 1 app duy nhất** (app NotebookLM clone) ở root — 2026-06-28.

## Commands

```powershell
# venv (Python 3.11+, không commit)
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py                 # http://localhost:8501

# Docker
docker compose up --build            # local, đọc GEMINI_API_KEY từ .env
docker build -t luonghenrynguyen/local-rag:latest .
```

## Architecture

Toàn bộ trong `app.py` (single-file). Thứ tự section quan trọng (vì `st.set_page_config`
phải là lệnh Streamlit đầu tiên): imports → constants → init_db → helpers → SQLite CRUD →
`@st.cache_resource` (chroma client, embeddings, llm) → vector helpers → page config →
session state → sidebar → guard → cột trái (nguồn) → cột phải (chat).

### Data layer (`data/`, gitignore)

```
data/
├── notebooks.db   # SQLite: notebooks, documents, chat_messages (FK ON DELETE CASCADE)
├── chroma/        # ChromaDB PersistentClient — 1 collection/notebook: nb_<uuid>
└── uploads/       # PDF gốc đặt theo <doc_uuid>.pdf
```

Mỗi chunk mang metadata `{doc_id, filename, page}` → xóa 1 tài liệu không cần re-index:
`collection.delete(where={"doc_id": ...})`.

### AI backend (sidebar ⚙️)

- `GEMINI_BASE` = `https://generativelanguage.googleapis.com/v1beta/openai/`; dùng `ChatOpenAI`
  (không cần thư viện google riêng). Key từ env `GEMINI_API_KEY` hoặc nhập trong sidebar.
- LM Studio: `http://localhost:1234/v1`; bản mới **bắt buộc API token** (hoặc tắt auth + restart server).
- **Embedding luôn local offline** (`all-MiniLM-L6-v2`) — không tốn quota, không gửi nội dung
  tài liệu ra ngoài khi index (chỉ câu hỏi + ngữ cảnh retrieve gửi cho LLM khi chat).
- `probe_backend(base_url, api_key)` GET `{base}/models` để test kết nối (chung cho cả 2 provider).
- Effective settings dùng chung: `st.session_state.eff_base_url / eff_model / eff_api_key`.

### Gotchas

- Phải nhập đúng **model id** (LM Studio: vd `google/gemma-4-e4b`, KHÔNG `local-model`;
  Gemini: `gemini-2.0-flash`). Model reasoning kiểu `qwen3.5-4b` trên LM Studio trả 400 → rỗng.
- Image nặng vì `sentence-transformers`→torch → Dockerfile cài **torch CPU** trước (`--index-url
  download.pytorch.org/whl/cpu`) để giảm còn ~1-2GB.

## Deploy / CI

- **CI = Docker publish lên Docker Hub** (`.github/workflows/docker-publish.yml`) →
  `luonghenrynguyen/local-rag`. Secrets: `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`. (CI Gitea cũ
  + registry nội bộ đã bỏ.)
- Coolify app `rag` (`ri5rc91sek2alzsm66ttvqy1`) hiện vẫn chạy image ingest-only cũ — sẽ trỏ
  sang image mới này khi redeploy (đặt env `GEMINI_API_KEY` trên Coolify). Xem Homelab/coolify.md.
