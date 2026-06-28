# ── 1. Imports ────────────────────────────────────────────────────────────────
import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

import chromadb
import streamlit as st
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── 2. Constants ──────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent / "data"
DB_PATH = DATA_DIR / "notebooks.db"
CHROMA_DIR = DATA_DIR / "chroma"
UPLOADS_DIR = DATA_DIR / "uploads"

# Gemini's OpenAI-compatible endpoint (works with langchain ChatOpenAI)
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"

# ── 3. Directory bootstrap + SQLite schema ────────────────────────────────────
for _d in (DATA_DIR, CHROMA_DIR, UPLOADS_DIR):
    _d.mkdir(exist_ok=True)


def init_db() -> None:
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript("""
        CREATE TABLE IF NOT EXISTS notebooks (
            id          TEXT PRIMARY KEY,
            name        TEXT NOT NULL UNIQUE,
            created_at  TEXT NOT NULL,
            lm_url      TEXT NOT NULL DEFAULT 'http://localhost:1234/v1',
            model_name  TEXT NOT NULL DEFAULT 'local-model',
            temperature REAL NOT NULL DEFAULT 0.1
        );
        CREATE TABLE IF NOT EXISTS documents (
            id           TEXT PRIMARY KEY,
            notebook_id  TEXT NOT NULL REFERENCES notebooks(id) ON DELETE CASCADE,
            filename     TEXT NOT NULL,
            file_size_kb INTEGER NOT NULL,
            chunk_count  INTEGER NOT NULL,
            uploaded_at  TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chat_messages (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            notebook_id TEXT NOT NULL REFERENCES notebooks(id) ON DELETE CASCADE,
            role        TEXT NOT NULL CHECK(role IN ('user','assistant')),
            content     TEXT NOT NULL,
            sources     TEXT,
            created_at  TEXT NOT NULL
        );
    """)
    con.commit()
    con.close()


init_db()

# ── 4. Helpers ────────────────────────────────────────────────────────────────
def _db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def probe_backend(base_url: str, api_key: str) -> tuple[bool, list[str], str]:
    """GET {base}/models to verify the backend (LM Studio / Gemini) is reachable."""
    import requests as _req
    url = base_url.rstrip("/")
    try:
        resp = _req.get(
            f"{url}/models",
            timeout=10,
            headers={"Authorization": f"Bearer {api_key}"},
        )
        resp.raise_for_status()
        data = resp.json()
        if "data" not in data:
            return False, [], f"Phản hồi không hợp lệ: {data}"
        models = [m["id"] for m in data["data"]]
        return True, models, ""
    except Exception as exc:
        return False, [], str(exc)


# ── 5. SQLite CRUD ────────────────────────────────────────────────────────────
def db_list_notebooks() -> list[dict]:
    with _db() as con:
        rows = con.execute(
            "SELECT id, name, created_at FROM notebooks ORDER BY created_at"
        ).fetchall()
    return [dict(r) for r in rows]


def db_get_notebook(nb_id: str) -> dict:
    with _db() as con:
        row = con.execute(
            "SELECT * FROM notebooks WHERE id=?", (nb_id,)
        ).fetchone()
    return dict(row) if row else {}


def db_create_notebook(name: str, lm_url: str, model_name: str, temp: float) -> str:
    nb_id = str(uuid.uuid4())
    with _db() as con:
        con.execute(
            "INSERT INTO notebooks (id,name,created_at,lm_url,model_name,temperature) "
            "VALUES (?,?,?,?,?,?)",
            (nb_id, name, _now(), lm_url, model_name, temp),
        )
    return nb_id


def db_rename_notebook(nb_id: str, new_name: str) -> None:
    with _db() as con:
        con.execute("UPDATE notebooks SET name=? WHERE id=?", (new_name, nb_id))


def db_delete_notebook(nb_id: str) -> None:
    with _db() as con:
        con.execute("DELETE FROM notebooks WHERE id=?", (nb_id,))


def db_list_documents(nb_id: str) -> list[dict]:
    with _db() as con:
        rows = con.execute(
            "SELECT id, filename, file_size_kb, chunk_count, uploaded_at "
            "FROM documents WHERE notebook_id=? ORDER BY uploaded_at",
            (nb_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def db_add_document(
    doc_id: str, nb_id: str, filename: str, size_kb: int, chunks: int
) -> None:
    with _db() as con:
        con.execute(
            "INSERT INTO documents (id,notebook_id,filename,file_size_kb,chunk_count,uploaded_at) "
            "VALUES (?,?,?,?,?,?)",
            (doc_id, nb_id, filename, size_kb, chunks, _now()),
        )


def db_delete_document(doc_id: str) -> None:
    with _db() as con:
        con.execute("DELETE FROM documents WHERE id=?", (doc_id,))


def db_load_chat(nb_id: str) -> list[dict]:
    with _db() as con:
        rows = con.execute(
            "SELECT role, content, sources FROM chat_messages "
            "WHERE notebook_id=? ORDER BY id",
            (nb_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def db_append_message(
    nb_id: str, role: str, content: str, sources: list | None
) -> None:
    with _db() as con:
        con.execute(
            "INSERT INTO chat_messages (notebook_id,role,content,sources,created_at) "
            "VALUES (?,?,?,?,?)",
            (nb_id, role, content, json.dumps(sources) if sources else None, _now()),
        )


def db_clear_chat(nb_id: str) -> None:
    with _db() as con:
        con.execute("DELETE FROM chat_messages WHERE notebook_id=?", (nb_id,))


# ── 6. Cached resources ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_chroma_client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


@st.cache_resource(show_spinner="Đang load embedding model...")
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


@st.cache_resource(show_spinner=False)
def get_llm(base_url: str, model: str, temperature: float, api_key: str) -> ChatOpenAI:
    return ChatOpenAI(
        base_url=base_url,
        api_key=api_key,
        model=model,
        temperature=temperature,
        max_tokens=1024,
        streaming=True,
    )


# ── 7. Vector store helpers ───────────────────────────────────────────────────
def _col_name(nb_id: str) -> str:
    return f"nb_{nb_id.replace('-', '_')}"


def get_vectorstore(nb_id: str) -> Chroma:
    return Chroma(
        client=get_chroma_client(),
        collection_name=_col_name(nb_id),
        embedding_function=get_embeddings(),
    )


def index_pdf(
    nb_id: str,
    doc_id: str,
    pdf_bytes: bytes,
    filename: str,
    chunk_size: int,
    chunk_overlap: int,
) -> int:
    dest = UPLOADS_DIR / f"{doc_id}.pdf"
    dest.write_bytes(pdf_bytes)
    docs = PyPDFLoader(str(dest)).load()
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    ).split_documents(docs)
    for c in chunks:
        c.metadata.update({"doc_id": doc_id, "filename": filename})
    get_vectorstore(nb_id).add_documents(chunks)
    return len(chunks)


def delete_doc_vectors(nb_id: str, doc_id: str) -> None:
    vs = get_vectorstore(nb_id)
    vs._collection.delete(where={"doc_id": doc_id})


def delete_notebook_vectors(nb_id: str) -> None:
    try:
        get_chroma_client().delete_collection(_col_name(nb_id))
    except Exception:
        pass


# ── 8. Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Kho RAG cá nhân",
    page_icon="📚",
    layout="wide",
)

# ── 9. Session state init ─────────────────────────────────────────────────────
_SS_DEFAULTS = {
    "active_nb_id": None,
    "rename_nb_id": None,
    "pending_delete_nb_id": None,
    "pending_delete_doc_id": None,
    "chunk_size": 500,
    "chunk_overlap": 100,
}
for _k, _v in _SS_DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ── 10. Sidebar ───────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📚 Kho RAG cá nhân")

    with st.expander("⚙️ Cài đặt AI backend", expanded=False):
        provider = st.radio(
            "Nhà cung cấp", ["Gemini API", "LM Studio (local)"],
            key="provider", horizontal=True,
        )
        if provider == "Gemini API":
            base_url = GEMINI_BASE
            st.caption(f"Endpoint: `{GEMINI_BASE}`")
            api_key = st.text_input(
                "Gemini API key", os.environ.get("GEMINI_API_KEY", ""),
                key="gemini_key", type="password",
                help="Tạo key tại https://aistudio.google.com/apikey",
            )
            model_name = st.text_input(
                "Model", "gemini-2.0-flash", key="gemini_model",
                help="VD: gemini-2.5-flash · gemini-2.0-flash · gemini-1.5-flash",
            )
        else:
            base_url = st.text_input(
                "Base URL", os.environ.get("MODEL_URL", "http://localhost:1234/v1"),
                key="lm_url", help="Kết thúc bằng /v1",
            )
            model_name = st.text_input(
                "Model", "local-model", key="lm_model",
                help="Tên model đang load trong LM Studio",
            )
            api_key = st.text_input(
                "API key", os.environ.get("MODEL_API_KEY", "lm-studio"),
                key="lm_api_key", type="password",
                help="Token LM Studio; để 'lm-studio' nếu đã tắt auth",
            )
        temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05, key="temperature")

        # Effective settings consumed by chat + connection test
        st.session_state.eff_base_url = base_url
        st.session_state.eff_model = model_name
        st.session_state.eff_api_key = api_key

        if st.button("🔌 Kiểm tra kết nối", key="btn_test_conn"):
            ok, models, err = probe_backend(base_url, api_key)
            if ok and models:
                st.success("✅ Kết nối OK")
                st.info("Model khả dụng:\n" + "\n".join(f"• `{m}`" for m in models[:15]))
            elif ok:
                st.warning("⚠️ Kết nối được nhưng không có model nào.")
            else:
                st.error(f"❌ Không kết nối được:\n{err}")

    st.markdown("---")
    st.subheader("📓 Notebooks")

    with st.expander("➕ Tạo notebook mới", expanded=False):
        new_name = st.text_input(
            "Tên notebook", key="new_nb_name", placeholder="VD: Luận văn, Sách giáo khoa..."
        )
        if st.button("Tạo", key="btn_create_nb"):
            name_stripped = new_name.strip()
            if name_stripped:
                try:
                    nb_id = db_create_notebook(
                        name_stripped,
                        st.session_state.eff_base_url,
                        st.session_state.eff_model,
                        st.session_state.temperature,
                    )
                    st.session_state.active_nb_id = nb_id
                    st.rerun()
                except sqlite3.IntegrityError:
                    st.error("Tên notebook đã tồn tại.")
            else:
                st.warning("Hãy nhập tên notebook.")

    notebooks = db_list_notebooks()
    if not notebooks:
        st.caption("Chưa có notebook nào.")

    for nb in notebooks:
        nb_id = nb["id"]
        is_active = nb_id == st.session_state.active_nb_id
        is_renaming = nb_id == st.session_state.rename_nb_id
        is_pending_del = nb_id == st.session_state.pending_delete_nb_id

        col_n, col_e, col_d = st.columns([5, 1, 1])
        with col_n:
            label = f"**{nb['name']}**" if is_active else nb["name"]
            if st.button(label, key=f"sel_{nb_id}", use_container_width=True):
                st.session_state.active_nb_id = nb_id
                st.session_state.rename_nb_id = None
                st.session_state.pending_delete_nb_id = None
                st.rerun()
        with col_e:
            if st.button("✏️", key=f"ren_{nb_id}", help="Đổi tên"):
                st.session_state.rename_nb_id = (
                    None if is_renaming else nb_id
                )
                st.rerun()
        with col_d:
            if st.button("🗑️", key=f"del_{nb_id}", help="Xóa notebook"):
                st.session_state.pending_delete_nb_id = (
                    None if is_pending_del else nb_id
                )
                st.rerun()

        if is_renaming:
            new_rname = st.text_input(
                "Tên mới", value=nb["name"], key=f"ren_input_{nb_id}"
            )
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Lưu", key=f"ren_save_{nb_id}"):
                    if new_rname.strip():
                        try:
                            db_rename_notebook(nb_id, new_rname.strip())
                            st.session_state.rename_nb_id = None
                            st.rerun()
                        except sqlite3.IntegrityError:
                            st.error("Tên đã tồn tại.")
            with c2:
                if st.button("Hủy", key=f"ren_cancel_{nb_id}"):
                    st.session_state.rename_nb_id = None
                    st.rerun()

        if is_pending_del:
            st.warning(f"Xóa **{nb['name']}**? Không thể hoàn tác.")
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Xác nhận", key=f"del_ok_{nb_id}", type="primary"):
                    delete_notebook_vectors(nb_id)
                    for doc in db_list_documents(nb_id):
                        _safe_unlink(UPLOADS_DIR / f"{doc['id']}.pdf")
                    db_delete_notebook(nb_id)
                    if st.session_state.active_nb_id == nb_id:
                        st.session_state.active_nb_id = None
                    st.session_state.pending_delete_nb_id = None
                    st.rerun()
            with c2:
                if st.button("Hủy", key=f"del_cancel_{nb_id}"):
                    st.session_state.pending_delete_nb_id = None
                    st.rerun()

# ── 11. Guard: no active notebook ─────────────────────────────────────────────
if not st.session_state.active_nb_id:
    st.title("📚 Kho RAG cá nhân")
    st.markdown(
        "Ứng dụng lưu trữ và tra cứu tài liệu PDF hoàn toàn offline, "
        "sử dụng LM Studio làm backend AI."
    )
    st.info("👈 Chọn hoặc tạo một notebook ở sidebar để bắt đầu.")
    st.stop()

nb = db_get_notebook(st.session_state.active_nb_id)
if not nb:
    st.session_state.active_nb_id = None
    st.rerun()

nb_id = nb["id"]
st.title(f"📓 {nb['name']}")

# ── 12 & 13. Two-column layout ────────────────────────────────────────────────
col_left, col_right = st.columns([2, 3], gap="large")

# ── 12. Left: Sources panel ───────────────────────────────────────────────────
with col_left:
    st.subheader("📂 Nguồn tài liệu")

    with st.expander("⚙️ Cài đặt chia đoạn", expanded=False):
        st.session_state.chunk_size = st.slider(
            "Chunk size", 200, 1000,
            st.session_state.chunk_size, 100,
            key=f"cs_{nb_id}",
        )
        st.session_state.chunk_overlap = st.slider(
            "Chunk overlap", 0, 200,
            st.session_state.chunk_overlap, 50,
            key=f"co_{nb_id}",
        )

    uploaded = st.file_uploader(
        "Thêm file PDF",
        type="pdf",
        accept_multiple_files=True,
        key=f"uploader_{nb_id}",
    )
    if uploaded:
        if st.button("📥 Lưu & lập chỉ mục", key="btn_index"):
            existing = {d["filename"] for d in db_list_documents(nb_id)}
            any_added = False
            for f in uploaded:
                if f.name in existing:
                    st.warning(f"'{f.name}' đã có trong notebook — bỏ qua.")
                    continue
                with st.spinner(f"Đang xử lý {f.name}..."):
                    doc_id = str(uuid.uuid4())
                    try:
                        n = index_pdf(
                            nb_id, doc_id, f.getvalue(), f.name,
                            st.session_state.chunk_size,
                            st.session_state.chunk_overlap,
                        )
                        db_add_document(doc_id, nb_id, f.name, f.size // 1024, n)
                        any_added = True
                        st.success(f"✅ {f.name} — {n} đoạn")
                    except Exception as e:
                        _safe_unlink(UPLOADS_DIR / f"{doc_id}.pdf")
                        st.error(f"Lỗi xử lý {f.name}: {e}")
            if any_added:
                st.rerun()

    st.markdown("---")
    docs = db_list_documents(nb_id)
    if not docs:
        st.caption("Chưa có tài liệu nào. Hãy upload PDF bên trên.")
    else:
        st.caption(f"{len(docs)} tài liệu")
        for doc in docs:
            doc_id = doc["id"]
            is_pending = doc_id == st.session_state.pending_delete_doc_id

            col_fn, col_x = st.columns([5, 1])
            with col_fn:
                st.markdown(f"📄 **{doc['filename']}**")
                st.caption(
                    f"{doc['chunk_count']} đoạn · "
                    f"{doc['file_size_kb']} KB · "
                    f"{doc['uploaded_at'][:10]}"
                )
            with col_x:
                if st.button("✕", key=f"deldoc_{doc_id}", help="Xóa tài liệu"):
                    st.session_state.pending_delete_doc_id = (
                        None if is_pending else doc_id
                    )
                    st.rerun()

            if is_pending:
                st.warning(f"Xóa **{doc['filename']}** khỏi notebook?")
                c1, c2 = st.columns(2)
                with c1:
                    if st.button("Xác nhận", key=f"deldoc_ok_{doc_id}", type="primary"):
                        delete_doc_vectors(nb_id, doc_id)
                        _safe_unlink(UPLOADS_DIR / f"{doc_id}.pdf")
                        db_delete_document(doc_id)
                        st.session_state.pending_delete_doc_id = None
                        st.rerun()
                with c2:
                    if st.button("Hủy", key=f"deldoc_cancel_{doc_id}"):
                        st.session_state.pending_delete_doc_id = None
                        st.rerun()

# ── 13. Right: Chat panel ─────────────────────────────────────────────────────
with col_right:
    st.subheader("💬 Cuộc trò chuyện")

    if not docs:
        st.info("👈 Thêm tài liệu PDF để bắt đầu đặt câu hỏi.")
        st.stop()

    history = db_load_chat(nb_id)

    # Render existing messages
    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                srcs = json.loads(msg["sources"])
                with st.expander("📎 Nguồn tham khảo"):
                    for i, s in enumerate(srcs, 1):
                        st.markdown(f"**[{i}]** {s}")

    if history:
        if st.button("🗑️ Xóa lịch sử chat", key="btn_clearchat"):
            db_clear_chat(nb_id)
            st.rerun()

    if prompt := st.chat_input(
        "Hỏi về nội dung tài liệu...", key=f"chat_{nb_id}"
    ):
        db_append_message(nb_id, "user", prompt, None)
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                retrieved = get_vectorstore(nb_id).as_retriever(
                    search_kwargs={"k": 4}
                ).invoke(prompt)

                context = "\n\n---\n\n".join(
                    f"[{d.metadata.get('filename', '?')} · "
                    f"Trang {d.metadata.get('page', 0) + 1}]\n"
                    f"{d.page_content}"
                    for d in retrieved
                )

                llm_messages = [
                    SystemMessage(
                        content=(
                            "Bạn là trợ lý AI hữu ích. Trả lời dựa trên tài liệu bên dưới.\n"
                            "Nếu không tìm thấy thông tin trong tài liệu, hãy nói rõ điều đó.\n\n"
                            f"TÀI LIỆU:\n{context}"
                        )
                    )
                ]
                # Include up to last 6 turns (12 messages) for context
                for m in history[-12:]:
                    cls = HumanMessage if m["role"] == "user" else AIMessage
                    llm_messages.append(cls(content=m["content"]))
                llm_messages.append(HumanMessage(content=prompt))

                llm = get_llm(
                    st.session_state.eff_base_url,
                    st.session_state.eff_model,
                    st.session_state.temperature,
                    st.session_state.eff_api_key,
                )
                placeholder = st.empty()
                full_response = ""
                for chunk in llm.stream(llm_messages):
                    full_response += chunk.content
                    placeholder.markdown(full_response + "▌")
                placeholder.markdown(full_response)

                sources = [
                    f"{d.metadata.get('filename', '?')} · "
                    f"Trang {d.metadata.get('page', 0) + 1} — "
                    f"{d.page_content[:160]}…"
                    for d in retrieved
                ]
                with st.expander("📎 Nguồn tham khảo"):
                    for i, s in enumerate(sources, 1):
                        st.markdown(f"**[{i}]** {s}")

                db_append_message(nb_id, "assistant", full_response, sources)

            except Exception as e:
                st.error(
                    f"❌ Lỗi gọi AI backend tại `{st.session_state.eff_base_url}` "
                    f"(model `{st.session_state.eff_model}`):\n\n{e}\n\n"
                    "Kiểm tra API key / model / kết nối mạng."
                )
