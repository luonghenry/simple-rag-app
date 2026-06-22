import os
import streamlit as st
import pandas as pd
from PyPDF2 import PdfReader
from bs4 import BeautifulSoup
from markdownify import markdownify as md
import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

# Cấu hình lưu trữ local
SAVE_DIR = "data"
os.makedirs(SAVE_DIR, exist_ok=True)

# Khởi tạo Local Embedding Model (Tải về máy và chạy offline hoàn toàn)
@st.cache_resource
def load_embedding_model():
    # Model này nhẹ (vài chục MB), chạy nhanh trên CPU và cho ra vector 384 chiều
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_embedding_model()


# Kết nối PostgreSQL — đọc cấu hình từ biến môi trường (để deploy Coolify)
def get_db_connection():
    conn = psycopg2.connect(
        host=os.getenv("PGHOST", "localhost"),
        dbname=os.getenv("PGDATABASE", "your_db_name"),
        user=os.getenv("PGUSER", "your_user"),
        password=os.getenv("PGPASSWORD", "your_password"),
        port=os.getenv("PGPORT", "5432"),
    )
    # Đăng ký adapter pgvector → cho phép truyền thẳng list/np.array vào cột vector
    register_vector(conn)
    return conn


def save_to_markdown(filename, content):
    """Lưu nội dung thành file .md local"""
    base_name = os.path.splitext(filename)[0]
    md_filename = f"{base_name}.md"
    filepath = os.path.join(SAVE_DIR, md_filename)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)
    return filepath


def save_to_postgres(filename, content):
    """Tạo embedding và lưu vào PostgreSQL (pgvector)"""
    try:
        # 1. Tạo Vector Embedding từ nội dung text
        embedding = model.encode(content)

        # 2. Insert vào DB (pgvector adapter đã đăng ký → truyền np.array/list trực tiếp)
        conn = get_db_connection()
        cur = conn.cursor()

        query = """
        INSERT INTO local_documents (filename, content, embedding)
        VALUES (%s, %s, %s);
        """
        cur.execute(query, (filename, content, embedding))

        conn.commit()
        cur.close()
        conn.close()
        return True
    except Exception as e:
        st.error(f"Lỗi Postgres: {e}")
        return False


# --- GIAO DIỆN STREAMLIT ---
st.title("📄 Document Processor (PostgreSQL + pgvector)")
st.subheader("Hỗ trợ PDF, HTML, Excel -> Local MD -> pgvector RAG")

uploaded_file = st.file_uploader("Chọn file tài liệu", type=["pdf", "html", "xlsx", "xls"])

if uploaded_file is not None:
    file_name = uploaded_file.name
    file_type = file_name.split(".")[-1]
    raw_text = ""

    with st.spinner("Đang xử lý file..."):
        if file_type == "pdf":
            pdf_reader = PdfReader(uploaded_file)
            for page in pdf_reader.pages:
                raw_text += page.extract_text() + "\n"

        elif file_type in ["html", "htm"]:
            soup = BeautifulSoup(uploaded_file.read(), "html.parser")
            raw_text = md(str(soup))

        elif file_type in ["xlsx", "xls"]:
            df = pd.read_excel(uploaded_file)
            raw_text = df.to_markdown(index=False)

    if raw_text.strip():
        st.success(f"Đọc file **{file_name}** thành công!")

        with st.expander("Xem trước nội dung Markdown"):
            st.code(raw_text, language="markdown")

        if st.button("Lưu & Đẩy vào PostgreSQL"):
            # 1. Lưu Local .md
            saved_path = save_to_markdown(file_name, raw_text)
            st.info(f"Đã lưu bản sao local tại: `{saved_path}`")

            # 2. Lưu vào Postgres + Vector
            with st.spinner("Đang hóa Vector và lưu vào DB..."):
                success = save_to_postgres(file_name, raw_text)
                if success:
                    st.success("🚀 Đã lưu vào PostgreSQL thành công! Toàn bộ dữ liệu đã được vector hóa để tra cứu RAG.")
    else:
        st.warning("Không thể trích xuất nội dung từ file.")
