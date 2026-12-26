import os
import hashlib

from pathlib import Path

from pypdf import PdfReader
from docx import Document as WordDocument

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


OLLAMA_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://ollama:11434"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "nomic-embed-text"
)

DB_PATH = os.getenv(
    "CHROMA_PATH",
    "/app/chroma_db"
)

DOCUMENT_PATH = os.getenv(
    "DOCUMENT_PATH",
    "/app/documents"
)


# Step 1: Load documents

def load_document(file_path):

    file_path = Path(file_path)

    extension = file_path.suffix.lower()

    documents = []

    if extension == ".pdf":

        reader = PdfReader(str(file_path))

        for page_number, page in enumerate(reader.pages):

            text = page.extract_text() or ""

            if text.strip():

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": file_path.name,
                            "page": page_number + 1
                        }
                    )
                )

    elif extension == ".docx":

        doc = WordDocument(str(file_path))

        text = "\n".join(
            p.text for p in doc.paragraphs
            if p.text.strip()
        )

        if text.strip():

            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": file_path.name}
                )
            )

    elif extension == ".txt":

        text = file_path.read_text(
            encoding="utf-8"
        )

        if text.strip():

            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": file_path.name}
                )
            )

    return documents


# Step 2: Chunking

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )

    return splitter.split_documents(documents)


# Step 3: Generate embeddings

def get_embeddings():

    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_URL
    )


# Step 4: Connect to ChromaDB

def get_vector_db():

    return Chroma(
        collection_name="rag_documents",
        embedding_function=get_embeddings(),
        persist_directory=DB_PATH
    )


# Step 5: Process and store documents

def ingest_document(file_path):

    documents = load_document(file_path)

    if not documents:
        return 0

    chunks = split_documents(documents)

    vector_db = get_vector_db()

    source = Path(file_path).name

    # Remove previous chunks of the same document.
    existing = vector_db.get(
        where={"source": source}
    )

    if existing["ids"\]:
        vector_db.delete(ids=existing["ids"])

    ids = []

    for index, chunk in enumerate(chunks):

        content = (
            source
            + str(index)
            + chunk.page_content
        )

        chunk_id = hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()

        ids.append(chunk_id)

    vector_db.add_documents(
        documents=chunks,
        ids=ids
    )

    return len(chunks)


# Step 6: Process GitHub documents

def ingest_all_documents():

    folder = Path(DOCUMENT_PATH)

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    results = {}

    for file_path in folder.iterdir():

        if file_path.suffix.lower() in [
            ".pdf",
            ".docx",
            ".txt"
        \]:

            count = ingest_document(file_path)

            results[file_path.name] = count

    return results
