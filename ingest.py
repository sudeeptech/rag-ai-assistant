import os
import hashlib

from pathlib import Path
from threading import Lock

from pypdf import PdfReader
from docx import Document as WordDocument

from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


# ==========================================
# FOLDER CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DOCUMENTS_DIR = BASE_DIR / "documents"

UPLOADS_DIR = BASE_DIR / "uploads"

EMBEDDINGS_DIR = os.getenv(
    "CHROMA_DIR",
    str(BASE_DIR / "embeddings")
)

SUPPORTED_TYPES = {
    ".pdf",
    ".docx",
    ".txt"
}

COLLECTION_NAME = "greenlake_knowledge"

INDEX_LOCK = Lock()


# ==========================================
# OLLAMA CONFIGURATION
# ==========================================

OLLAMA_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://ollama:11434"
)

EMBEDDING_MODEL = os.getenv(
    "OLLAMA_EMBED_MODEL",
    "nomic-embed-text"
)


# ==========================================
# INITIALIZE CHROMADB
# ==========================================

def get_vectorstore():

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_URL
    )

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=EMBEDDINGS_DIR
    )

    return vectorstore


# ==========================================
# LOAD PDF DOCUMENTS
# ==========================================

def load_pdf(file_path):

    documents = []

    reader = PdfReader(str(file_path))

    if reader.is_encrypted:
        raise ValueError(
            f"Encrypted PDF is not supported: {file_path.name}"
        )

    source = (
        f"{file_path.parent.name}/{file_path.name}"
    )

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        text = page.extract_text() or ""

        if text.strip():

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": source,
                        "page": page_number
                    }
                )
            )

    return documents


# ==========================================
# LOAD WORD DOCUMENTS
# ==========================================

def load_docx(file_path):

    word_document = WordDocument(
        str(file_path)
    )

    paragraphs = [
        paragraph.text
        for paragraph in word_document.paragraphs
        if paragraph.text.strip()
    ]

    for table in word_document.tables:

        for row in table.rows:

            row_text = " | ".join(
                cell.text
                for cell in row.cells
            )

            paragraphs.append(row_text)

    text = "\n".join(paragraphs)

    if not text.strip():
        return []

    source = (
        f"{file_path.parent.name}/{file_path.name}"
    )

    return [
        Document(
            page_content=text,
            metadata={
                "source": source
            }
        )
    ]


# ==========================================
# LOAD TEXT DOCUMENTS
# ==========================================

def load_txt(file_path):

    text = file_path.read_text(
        encoding="utf-8-sig"
    )

    if not text.strip():
        return []

    source = (
        f"{file_path.parent.name}/{file_path.name}"
    )

    return [
        Document(
            page_content=text,
            metadata={
                "source": source
            }
        )
    ]


# ==========================================
# DOCUMENT LOADER
# ==========================================

def load_document(file_path):

    extension = file_path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(file_path)

    elif extension == ".docx":
        return load_docx(file_path)

    elif extension == ".txt":
        return load_txt(file_path)

    return []


# ==========================================
# DOCUMENT CHUNKING
# ==========================================

def split_documents(documents):

    text_splitter = (
        RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
            length_function=len
        )
    )

    chunks = text_splitter.split_documents(
        documents
    )

    return chunks


# ==========================================
# GENERATE FILE HASH
# ==========================================

def generate_file_hash(file_path):

    file_bytes = file_path.read_bytes()

    return hashlib.sha256(
        file_bytes
    ).hexdigest()


# ==========================================
# INGEST DOCUMENTS
# ==========================================

def ingest_documents():

    with INDEX_LOCK:

        DOCUMENTS_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        UPLOADS_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        Path(EMBEDDINGS_DIR).mkdir(
            parents=True,
            exist_ok=True
        )

        vectorstore = get_vectorstore()

        existing_data = vectorstore.get(
            include=["metadatas"]
        )

        existing_sources = {}

        for document_id, metadata in zip(
            existing_data["ids"],
            existing_data["metadatas"]
        ):

            source = metadata.get(
                "source",
                ""
            )

            existing_sources.setdefault(
                source,
                []
            ).append(
                (document_id, metadata)
            )

        current_files = {}

        for folder in [
            DOCUMENTS_DIR,
            UPLOADS_DIR
        ]:

            for file_path in folder.iterdir():

                if not file_path.is_file():
                    continue

                if (
                    file_path.suffix.lower()
                    not in SUPPORTED_TYPES
                ):
                    continue

                source = (
                    f"{folder.name}/{file_path.name}"
                )

                current_files[source] = file_path

        # Remove embeddings for deleted files.

        removed_files = 0

        for source, entries in existing_sources.items():

            if source not in current_files:

                vectorstore.delete(
                    ids=[
                        document_id
                        for document_id, _ in entries
                    ]
                )

                removed_files += 1

        processed_files = 0
        total_chunks = 0

        for source, file_path in current_files.items():

            file_hash = generate_file_hash(
                file_path
            )

            previous_entries = (
                existing_sources.get(
                    source,
                    []
                )
            )

            # Skip documents that have not changed.

            if previous_entries:

                unchanged = all(
                    metadata.get("sha256") == file_hash
                    for _, metadata in previous_entries
                )

                if unchanged:
                    continue

            documents = load_document(
                file_path
            )

            chunks = split_documents(
                documents
            )

            chunk_ids = []

            for index, chunk in enumerate(chunks):

                chunk.metadata["sha256"] = file_hash

                chunk_id = hashlib.sha256(
                    f"{source}:{file_hash}:{index}".encode()
                ).hexdigest()

                chunk_ids.append(chunk_id)

            # Store new embeddings in ChromaDB.

            if chunks:

                vectorstore.add_documents(
                    documents=chunks,
                    ids=chunk_ids
                )

            # Remove old embeddings after indexing.

            if previous_entries:

                old_ids = [
                    document_id
                    for document_id, _ in previous_entries
                    if document_id not in chunk_ids
                ]

                if old_ids:

                    vectorstore.delete(
                        ids=old_ids
                    )

            processed_files += 1

            total_chunks += len(chunks)

        return {
            "processed_files": processed_files,
            "total_chunks": total_chunks,
            "removed_files": removed_files,
            "total_files": len(current_files)
        }


# ==========================================
# RUN INGESTION
# ==========================================

if __name__ == "__main__":

    result = ingest_documents()

    print("Document ingestion completed.")

    print(
        f"Processed files: "
        f"{result['processed_files']}"
    )

    print(
        f"Generated chunks: "
        f"{result['total_chunks']}"
    )

    print(
        f"Removed files: "
        f"{result['removed_files']}"
    )
