import os
import hashlib
from pathlib import Path

from pypdf import PdfReader
from docx import Document

from langchain_core.documents import Document as LCDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


DOCUMENT_DIR = Path("documents")
UPLOAD_DIR = Path("uploads")

EMBEDDINGS_DIR = os.getenv(
    "CHROMA_DIR",
    "./embeddings"
)

OLLAMA_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://ollama:11434"
)

EMBED_MODEL = os.getenv(
    "OLLAMA_EMBED_MODEL",
    "nomic-embed-text"
)

COLLECTION_NAME = "greenlake_documents"

SUPPORTED_TYPES = {".pdf", ".docx", ".txt"}


def get_vectorstore():
    embeddings = OllamaEmbeddings(
        model=EMBED_MODEL,
        base_url=OLLAMA_URL
    )

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=EMBEDDINGS_DIR
    )


def load_document(path):
    path = Path(path)
    extension = path.suffix.lower()

    source = f"{path.parent.name}/{path.name}"

    documents = []

    if extension == ".pdf":
        reader = PdfReader(str(path))

        for page_number, page in enumerate(
            reader.pages, 1
        ):
            text = page.extract_text() or ""

            if text.strip():
                documents.append(
                    LCDocument(
                        page_content=text,
                        metadata={
                            "source": source,
                            "page": page_number
                        }
                    )
                )

    elif extension == ".docx":
        doc = Document(str(path))

        text = "\n".join(
            paragraph.text
            for paragraph in doc.paragraphs
            if paragraph.text.strip()
        )

        if text.strip():
            documents.append(
                LCDocument(
                    page_content=text,
                    metadata={"source": source}
                )
            )

    elif extension == ".txt":
        text = path.read_text(
            encoding="utf-8"
        )

        if text.strip():
            documents.append(
                LCDocument(
                    page_content=text,
                    metadata={"source": source}
                )
            )

    return documents


def ingest_documents():
    DOCUMENT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    UPLOAD_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    Path(EMBEDDINGS_DIR).mkdir(
        parents=True,
        exist_ok=True
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    vectorstore = get_vectorstore()

    total_chunks = 0

    for folder in [DOCUMENT_DIR, UPLOAD_DIR]:

        for path in folder.iterdir():

            if not path.is_file():
                continue

            if path.suffix.lower() not in SUPPORTED_TYPES:
                continue

            documents = load_document(path)

            chunks = splitter.split_documents(
                documents
            )

            if not chunks:
                continue

            source = f"{folder.name}/{path.name}"

            file_hash = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()

            ids = []

            for index, chunk in enumerate(chunks):
                chunk_id = hashlib.sha256(
                    f"{source}:{file_hash}:{index}".encode()
                ).hexdigest()

                chunk.metadata["file_hash"] = file_hash
                ids.append(chunk_id)

            existing = vectorstore.get(
                where={"source": source}
            )

            if existing["ids"]:
                vectorstore.delete(
                    ids=existing["ids"]
                )

            vectorstore.add_documents(
                documents=chunks,
                ids=ids
            )

            total_chunks += len(chunks)

    return total_chunks


if __name__ == "__main__":
    count = ingest_documents()
    print(f"Indexed {count} chunks.")
