import os
import hmac
import logging

from pathlib import Path

import streamlit as st

from ingest import (
    DOCUMENTS_DIR,
    UPLOADS_DIR,
    SUPPORTED_TYPES,
    ingest_documents
)

from rag_pipeline import ask_question


# ==========================================
# LOGGING CONFIGURATION
# ==========================================

logging.basicConfig(
    level=logging.INFO
)


# ==========================================
# STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="GreenLake RAG Assistant",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# CREATE REQUIRED FOLDERS
# ==========================================

DOCUMENTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

UPLOADS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# APPLICATION HEADER
# ==========================================

st.title("📚 HPE GreenLake RAG Assistant")

st.caption(
    "Python | Streamlit | LangChain | "
    "ChromaDB | Ollama"
)

st.info(
    "Ask questions based on indexed documents. "
    "Only upload documents you have permission to share. "
    "This is an independent demonstration application, "
    "not an official HPE support channel."
)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.header("📂 Document Management")

    st.write(
        "Upload documents and generate "
        "embeddings using Ollama."
    )

    st.divider()

    # ======================================
    # ADMIN AUTHENTICATION
    # ======================================

    admin_password = os.getenv(
        "ADMIN_PASSWORD",
        ""
    )

    if not admin_password:

        st.warning(
            "Document uploads are disabled "
            "until ADMIN_PASSWORD is configured."
        )

        authorized = False

    else:

        entered_password = st.text_input(
            "Administrator Password",
            type="password"
        )

        authorized = (
            bool(entered_password)
            and hmac.compare_digest(
                entered_password,
                admin_password
            )
        )

    # ======================================
    # DOCUMENT UPLOAD SECTION
    # ======================================

    if authorized:

        st.success(
            "Administrator access enabled"
        )

        st.subheader("📤 Upload Documents")

        uploaded_files = st.file_uploader(
            "Select PDF, DOCX or TXT files",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True
        )

        if st.button(
            "Upload and Generate Embeddings",
            use_container_width=True
        ):

            if not uploaded_files:

                st.warning(
                    "Please select at least one file."
                )

            else:

                try:

                    for uploaded_file in uploaded_files:

                        filename = Path(
                            uploaded_file.name
                        ).name

                        extension = Path(
                            filename
                        ).suffix.lower()

                        if extension not in SUPPORTED_TYPES:

                            raise ValueError(
                                "Unsupported file type."
                            )

                        file_data = (
                            uploaded_file.getvalue()
                        )

                        # Maximum 20 MB per file.

                        if len(file_data) > 20 * 1024 * 1024:

                            raise ValueError(
                                "Maximum file size is 20 MB."
                            )

                        destination = (
                            UPLOADS_DIR / filename
                        )

                        destination.write_bytes(
                            file_data
                        )

                    with st.spinner(
                        "Loading documents, creating "
                        "chunks and generating embeddings..."
                    ):

                        result = ingest_documents()

                    st.success(
                        "Document processing completed!"
                    )

                    st.write(
                        "Processed files:",
                        result["processed_files"]
                    )

                    st.write(
                        "Generated chunks:",
                        result["total_chunks"]
                    )

                except Exception:

                    logging.exception(
                        "Document upload failed"
                    )

                    st.error(
                        "Document processing failed. "
                        "Please check the application logs."
                    )

        st.divider()

        # ======================================
        # GITHUB DOCUMENT SYNCHRONIZATION
        # ======================================

        st.subheader("🔄 Synchronize Documents")

        if st.button(
            "Sync GitHub Documents",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Synchronizing documents..."
                ):

                    result = ingest_documents()

                st.success(
                    "Document synchronization completed."
                )

                st.write(result)

            except Exception:

                logging.exception(
                    "Document synchronization failed"
                )

                st.error(
                    "Synchronization failed. "
                    "Please check the application logs."
                )

        st.divider()

        # ======================================
        # DISPLAY PRELOADED DOCUMENTS
        # ======================================

        st.subheader("📄 GitHub Documents")

        github_documents = sorted(
            [
                file.name
                for file in DOCUMENTS_DIR.iterdir()
                if file.is_file()
                and file.suffix.lower()
                in SUPPORTED_TYPES
            ]
        )

        if github_documents:

            for filename in github_documents:

                st.write(
                    f"📄 {filename}"
                )

        else:

            st.caption(
                "No preloaded documents found."
            )

        st.divider()

        # ======================================
        # DISPLAY UPLOADED DOCUMENTS
        # ======================================

        st.subheader("📤 Uploaded Documents")

        uploaded_documents = sorted(
            [
                file.name
                for file in UPLOADS_DIR.iterdir()
                if file.is_file()
                and file.suffix.lower()
                in SUPPORTED_TYPES
            ]
        )

        if uploaded_documents:

            for filename in uploaded_documents:

                st.write(
                    f"📄 {filename}"
                )

        else:

            st.caption(
                "No uploaded documents found."
            )

    else:

        st.caption(
            "Enter the administrator password "
            "to upload and index documents."
        )


# ==========================================
# CHAT INTERFACE
# ==========================================

st.subheader("💬 Ask Your Documents")

st.write(
    "Enter a question to retrieve information "
    "from your indexed knowledge base."
)


# ==========================================
# INITIALIZE CHAT HISTORY
# ==========================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# ==========================================
# DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )

        if message.get("sources"):

            with st.expander(
                "📚 View Sources"
            ):

                for source, page in message["sources"]:

                    if page:

                        st.write(
                            f"{source} | Page {page}"
                        )

                    else:

                        st.write(source)


# ==========================================
# USER QUESTION
# ==========================================

question = st.chat_input(
    "Ask a question about your documents..."
)


# ==========================================
# GENERATE RAG RESPONSE
# ==========================================

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Searching documents and "
                "generating an answer..."
            ):

                answer, sources = ask_question(
                    question
                )

            st.markdown(answer)

            # Display source references.

            if sources:

                with st.expander(
                    "📚 View Sources"
                ):

                    for source, page in sources:

                        if page:

                            st.write(
                                f"{source} | Page {page}"
                            )

                        else:

                            st.write(source)

        except Exception:

            logging.exception(
                "RAG response generation failed"
            )

            answer = (
                "Unable to generate an answer. "
                "Please try again later."
            )

            sources = []

            st.error(answer)

    # Save assistant response.

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources
        }
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Developed by Lankababu Kanumuri | "
    "Kanumuri AI Tech Solutions"
)
