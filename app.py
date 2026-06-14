import os
from pathlib import Path

import streamlit as st

from utils.pdf_reader import extract_text
from utils.text_splitter import split_text

from utils.embeddings import (
    create_embeddings,
    embed_query
)

from utils.vector_store import (
    store_embeddings,
    search_query
)

from utils.chatbot import ask_gemini


# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="AI PDF Assistant",
    page_icon="🤖",
    layout="wide"
)


# ---------------- CUSTOM CSS ---------------- #

st.markdown("""
<style>

.main {
    background-color: #0E1117;
    color: white;
}

.stTextInput input {
    border-radius: 10px;
}

.stButton button {
    border-radius: 10px;
    background-color: #FF4B4B;
    color: white;
}

.chat-box {
    padding: 15px;
    border-radius: 10px;
    margin-bottom: 10px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- TITLE ---------------- #

st.title("🤖 AI PDF Assistant")

st.markdown(
    "Chat with any PDF using AI 🚀"
)


# ---------------- SIDEBAR ---------------- #

with st.sidebar:

    st.header("📄 Upload PDF")

    uploaded_file = st.file_uploader(
        "Choose your PDF",
        type=["pdf"]
    )

    st.markdown("---")

    st.markdown("### Features")
    st.markdown("""
    ✅ AI Question Answering  
    ✅ Semantic Search  
    ✅ FAISS Vector DB  
    ✅ OCR Support  
    ✅ Groq LLM
    """)

    # Validate OCR environment paths so users can see setup issues immediately.
    tesseract_cmd = os.getenv(
        "TESSERACT_CMD",
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    )
    poppler_path = os.getenv(
        "POPPLER_PATH",
        r"C:\poppler\poppler-26.02.0\Library\bin",
    )

    tesseract_ok = Path(tesseract_cmd).is_file()
    poppler_ok = Path(poppler_path).is_dir()

    if not tesseract_ok or not poppler_ok:
        st.warning("OCR configuration issue detected. Please verify your Tesseract and Poppler paths.")
        if not tesseract_ok:
            st.write(f"- TESSERACT_CMD is invalid: `{tesseract_cmd}`")
        if not poppler_ok:
            st.write(f"- POPPLER_PATH is invalid: `{poppler_path}`")
    else:
        st.info("OCR paths are configured correctly.")

    # (Removed) sample PDF download option

# ---------------- MAIN APP ---------------- #

if uploaded_file:

    st.success("PDF uploaded successfully!")

    with st.spinner("Reading PDF..."):

        text = extract_text(uploaded_file)
        st.write(text[:5000])

    if text:

        chunks = split_text(text)

        with st.spinner("Creating embeddings..."):

            embeddings = create_embeddings(
                chunks
            )

        index = store_embeddings(
            embeddings
        )

        st.success("AI is ready!")

        question = st.chat_input(
            "Ask something about your PDF..."
        )

        if question:

            with st.chat_message("user"):

                st.write(question)

            query_embedding = embed_query(
                question
            )

            indices = search_query(
                query_embedding,
                index
            )

            context = ""

            for idx in indices[0]:

                context += chunks[idx]

            with st.spinner("Thinking..."):

                answer = ask_gemini(
                    context,
                    question
                )

            with st.chat_message("assistant"):

                st.write(answer)

    else:

        st.error("No text found in PDF")


# ---------------- FOOTER ---------------- #

st.markdown("---")

st.markdown(
    "Built with ❤️ using Streamlit + FAISS + Groq"
)