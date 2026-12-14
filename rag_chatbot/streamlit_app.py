
import os
import hashlib
import html
from pathlib import Path
from io import BytesIO

import streamlit as st
from dotenv import load_dotenv
from rag_core import RAGChatbot

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4


# ================= CONFIGURATION =================

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "documents"

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")


# ================= PAGE SETTINGS =================

st.set_page_config(
    page_title="RAG AI Chatbot",
    page_icon="🤖",
    layout="wide"
)


# ================= CUSTOM CSS =================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #f4edff, #ffffff);
}

[data-testid="stSidebar"] {
    background-color: #241044;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    text-align: center;
    color: #5b21b6;
    font-size: 38px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #555;
    font-size: 17px;
}

[data-testid="stFileUploader"] {
    background-color: #f3e8ff;
    padding: 15px;
    border-radius: 12px;
}

[data-testid="stFileUploader"] * {
    color: #241044 !important;
}

[data-testid="stFileUploader"] button {
    background-color: #6d28d9 !important;
    color: white !important;
}

.stButton > button {
    background-color: #6d28d9;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px;
}

.stButton > button:hover {
    background-color: #4c1d95;
    color: white;
}

[data-testid="stChatMessage"] {
    background-color: #ffffff;
    border-radius: 12px;
    padding: 12px;
}

</style>
""", unsafe_allow_html=True)


# ================= CHECK API KEY =================

if not API_KEY:
    st.error(
        "Gemini API key not found. "
        "Please check your .env file."
    )
    st.stop()


# ================= DOCUMENT FOLDER =================

DOCS_DIR.mkdir(exist_ok=True)


# ================= CHATBOT FUNCTION =================

def create_chatbot():
    return RAGChatbot(
        api_key=API_KEY,
        docs_folder=str(DOCS_DIR)
    )


# ================= SESSION STATE =================

if "chatbot" not in st.session_state:
    st.session_state.chatbot = create_chatbot()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "summary" not in st.session_state:
    st.session_state.summary = ""


# ================= PDF GENERATION =================

def create_chat_pdf(messages):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4
    )

    styles = getSampleStyleSheet()
    story = []

    story.append(
        Paragraph(
            "RAG AI Chatbot Conversation",
            styles["Title"]
        )
    )

    story.append(Spacer(1, 20))

    for message in messages:

        role = message["role"].capitalize()

        content = html.escape(
            message["content"]
        ).replace("\n", "<br/>")

        story.append(
            Paragraph(
                f"<b>{role}:</b> {content}",
                styles["BodyText"]
            )
        )

        story.append(Spacer(1, 12))

    document.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# ================= SIDEBAR =================

with st.sidebar:

    st.title("🤖 RAG AI Chatbot")

    st.write("Upload your documents and ask questions.")

    st.divider()

    st.subheader("📁 Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF, TXT or MD file",
        type=["pdf", "txt", "md"]
    )

    if uploaded_file is not None:
        st.success(
            f"Selected: {uploaded_file.name}"
        )

    if st.button(
        "📤 Upload and Index Document",
        use_container_width=True
    ):

        if uploaded_file is None:

            st.warning("Please select a document first.")

        else:

            try:

                file_bytes = uploaded_file.getvalue()

                file_hash = hashlib.sha256(
                    file_bytes
                ).hexdigest()[:12]

                safe_name = Path(
                    uploaded_file.name
                ).name

                file_path = DOCS_DIR / (
                    f"{file_hash}_{safe_name}"
                )

                with st.spinner(
                    "Uploading and indexing document..."
                ):

                    if not file_path.exists():
                        file_path.write_bytes(file_bytes)

                    # Re-index documents
                    st.session_state.chatbot = create_chatbot()

                    st.session_state.messages = []
                    st.session_state.summary = ""

                st.success(
                    "Document uploaded and indexed successfully!"
                )

                # ================= AUTOMATIC SUMMARY =================

                with st.spinner(
                    "Gemini AI is generating your document summary..."
                ):

                    summary_prompt = f"""
                    Summarize the uploaded document named {safe_name}.

                    Give the answer using these headings:

                    1. Introduction
                    2. Main Topic
                    3. Important Points
                    4. Key Concepts
                    5. Important Information
                    6. Conclusion

                    Use simple English.
                    Use clear headings and bullet points.
                    Base your answer on the retrieved document content.
                    If information is unavailable, say so.
                    """

                    summary = st.session_state.chatbot.ask(
                        summary_prompt
                    )

                    st.session_state.summary = summary

                st.success(
                    "AI document summary generated!"
                )

                st.rerun()

            except Exception as e:

                st.error(
                    f"Upload or summary failed: {e}"
                )

    st.divider()

    # ================= UPLOADED DOCUMENTS =================

    st.subheader("📚 Uploaded Documents")

    documents = [
        file for file in DOCS_DIR.iterdir()
        if file.is_file()
        and file.suffix.lower() in [".pdf", ".txt", ".md"]
    ]

    if documents:

        for file in documents:
            st.write(f"📄 {file.name}")

    else:

        st.info("No documents uploaded yet.")

    st.divider()

    # ================= CLEAR CHAT =================

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()

    st.caption("Built with Streamlit + Gemini AI")


# ================= MAIN PAGE =================

st.markdown(
    '<div class="main-title">🤖 RAG AI Chatbot</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Ask questions and understand your uploaded documents'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ================= AUTOMATIC DOCUMENT SUMMARY =================

if st.session_state.summary:

    st.subheader("📖 AI Document Summary")

    st.markdown(
        st.session_state.summary
    )

    st.divider()


# ================= CHAT SECTION =================

st.subheader("💬 Chat with Your Documents")

if not st.session_state.messages:

    st.info(
        "Welcome! Upload a document from the sidebar "
        "and ask your questions here."
    )


# ================= DISPLAY CHAT HISTORY =================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ================= CHAT INPUT =================

prompt = st.chat_input(
    "Ask something about your uploaded documents..."
)

if prompt:

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("Gemini AI is thinking..."):

            try:

                answer = st.session_state.chatbot.ask(
                    prompt
                )

                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:

                st.error(
                    f"Unable to generate answer: {e}"
                )


# ================= DOWNLOAD CHAT AS PDF =================

if st.session_state.messages:

    st.divider()

    st.subheader("📥 Download Conversation")

    pdf_data = create_chat_pdf(
        st.session_state.messages
    )

    st.download_button(
        label="Download Chat as PDF",
        data=pdf_data,
        file_name="rag_chatbot_conversation.pdf",
        mime="application/pdf",
        use_container_width=True
    )
