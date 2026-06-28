# Kho RAG cá nhân

Ứng dụng hỏi đáp với tài liệu PDF, chạy hoàn toàn offline. Nhiều notebook riêng biệt, dữ liệu lưu vĩnh viễn, lịch sử chat tồn tại qua mọi session — giao diện kiểu NotebookLM.

**Stack:** Streamlit · LangChain · ChromaDB · sentence-transformers · LM Studio

---

## Yêu cầu

- Python 3.11
- [LM Studio](https://lmstudio.ai) đang chạy với Server bật, bind address `0.0.0.0`, port `1234`

---

## Cách chạy

### Chạy trực tiếp (local)

```powershell
# 1. Tạo và kích hoạt virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Cài dependencies
pip install -r requirements.txt

# 3. Chạy app
streamlit run app.py
```

Mở trình duyệt tại `http://localhost:8501`.

### Chạy bằng Docker

```powershell
docker-compose up --build
```

Mở trình duyệt tại `http://localhost:8501`.

> **Lưu ý Docker:** LM Studio phải bind trên `0.0.0.0` (không phải `127.0.0.1`). Container kết nối tới host qua `host.docker.internal:1234` — không dùng IP trực tiếp. Dữ liệu được mount vào `./data` trên máy host nên không mất khi rebuild container.

---

## Cấu hình LM Studio

Trong sidebar của app, mở **⚙️ Cài đặt LM Studio** và điền:

| Trường | Giá trị mặc định | Ghi chú |
|---|---|---|
| Base URL | `http://localhost:1234/v1` | Khi chạy Docker: `http://host.docker.internal:1234/v1` (tự động) |
| Tên model | `local-model` | Phải khớp với tên model đang load trong LM Studio |
| Temperature | `0.1` | Thấp hơn = trả lời sát tài liệu hơn |

---

## Cấu trúc dữ liệu

Toàn bộ dữ liệu lưu trong thư mục `data/` (tự tạo khi chạy lần đầu):

```
data/
├── notebooks.db    # SQLite: danh sách notebook, document, lịch sử chat
├── chroma/         # ChromaDB: vector embeddings (1 collection/notebook)
└── uploads/        # File PDF gốc, đặt tên theo UUID
```

---

## Tính năng

- **Nhiều notebook** — tạo, đổi tên, xóa notebook độc lập
- **Upload nhiều PDF** vào mỗi notebook, xóa từng file không cần re-index
- **Chat có nhớ lịch sử** — lưu SQLite, tồn tại sau khi tắt/mở lại app
- **Streaming response** — câu trả lời hiện từng từ
- **Trích dẫn nguồn** — mỗi câu trả lời kèm trang và đoạn tham khảo
