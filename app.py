import streamlit as st

from pathlib import Path

from ingest import (
    ingest_document,
    ingest_all_documents,
    DOCUMENT_PATH
)

from rag import generate_answer


st.set_page_config(
    page_title="Kanumuri RAG AI Assistant",
    page_icon="🤖",
    layout="wide"
)


st.title("🤖 Kanumuri RAG AI Assistant")

st.write(
    "Ask questions from your documents "
    "using Retrieval-Augmented Generation."
)


# Sidebar

with st.sidebar:

    st.header("📁 Document Management")

    st.info(
        "Supported formats: PDF, DOCX, TXT"
    )

    uploaded_files = st.file_uploader(
        "Upload Documents",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )

    if st.button("Process Uploaded Documents"):

        if uploaded_files:

            Path(DOCUMENT_PATH).mkdir(
                parents=True,
                exist_ok=True
            )

            for uploaded_file in uploaded_files:

                file_path = (
                    Path(DOCUMENT_PATH)
                    / Path(uploaded_file.name).name
                )

                file_path.write_bytes(
                    uploaded_file.getbuffer()
                )

                with st.spinner(
                    f"Processing {uploaded_file.name}"
                ):

                    try:

                        count = ingest_document(
                            file_path
                        )

                        st.success(
                            f"{uploaded_file.name}: "
                            f"{count} chunks stored"
                        )

                    except Exception as error:

                        st.error(str(error))

        else:

            st.warning(
                "Please upload a document."
            )

    st.divider()

    if st.button("Process GitHub Documents"):

        with st.spinner("Processing documents..."):

            try:

                results = ingest_all_documents()

                if results:

                    for name, count in results.items():

                        st.success(
                            f"{name}: {count} chunks"
                        )

                else:

                    st.warning(
                        "No documents found."
                    )

            except Exception as error:

                st.error(str(error))


# Chat Interface

st.header("💬 Ask Your Documents")


if "messages" not in st.session_state:

    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


question = st.chat_input(
    "Ask a question about your documents..."
)


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Searching documents..."):

            try:

                answer, sources = generate_answer(
                    question
                )

                st.markdown(answer)

                if sources:

                    st.write("**Sources:**")

                    for source in sources:

                        st.write(f"- {source}")

                message = answer

                if sources:

                    message += (
                        "\n\n**Sources:**\n"
                        + "\n".join(
                            f"- {source}"
                            for source in sources
                        )
                    )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": message
                })

            except Exception as error:

                st.error(
                    f"Error: {error}"
                )
