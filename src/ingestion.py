
import uuid
from pathlib import Path

import pypdf
import docx2txt

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src.config import COLLECTION_NAME, EMBEDDING_MODEL
from src.text_splitter import split_documents
from src.vector_db import get_qdrant_client


def load_document(file_path):
    """Load PDF, DOCX, TXT or Markdown documents."""

    file_path = Path(file_path).resolve()
    extension = file_path.suffix.lower()

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    documents = []

    if extension == ".pdf":
        reader = pypdf.PdfReader(str(file_path))

        for page_number, page in enumerate(reader.pages):

            text = page.extract_text() or ""

            if text.strip():
                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": str(file_path),
                            "page": page_number
                        }
                    )
                )

    elif extension == ".docx":
        text = docx2txt.process(str(file_path))

        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": str(file_path)}
                )
            )

    elif extension in [".txt", ".md"]:
        text = file_path.read_text(encoding="utf-8")

        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": str(file_path)}
                )
            )

    else:
        raise ValueError(f"Unsupported file format: {extension}")

    if not documents:
        raise ValueError("No readable text found in the document.")

    return documents


def delete_existing_document(client, file_path):
    """Delete previously stored chunks belonging to this document."""

    response = client.post(
        f"/collections/{COLLECTION_NAME}/points/delete",
        params={"wait": "true"},
        json={
            "filter": {
                "must": [
                    {
                        "key": "metadata.source",
                        "match": {
                            "value": str(Path(file_path).resolve())
                        }
                    }
                ]
            }
        }
    )

    response.raise_for_status()


def store_chunks(chunks):
    """Generate embeddings and store chunks in Qdrant."""

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL
    )

    texts = [chunk.page_content for chunk in chunks]

    # Step 1: Generate embeddings for new chunks
    vectors = embeddings.embed_documents(texts)

    client = get_qdrant_client()

    try:
        # Step 2: Identify the source document
        source = chunks[0].metadata["source"]

        # Step 3: Delete previously stored chunks of this document
        delete_existing_document(client, source)

        # Step 4: Prepare new Qdrant points
        points = []

        for chunk, vector in zip(chunks, vectors):

            points.append({
                "id": str(uuid.uuid4()),

                "vector": vector,

                "payload": {
                    "page_content": chunk.page_content,
                    "metadata": chunk.metadata
                }
            })

        # Step 5: Insert new points into Qdrant
        response = client.put(
            f"/collections/{COLLECTION_NAME}/points",
            params={"wait": "true"},
            json={"points": points}
        )

        response.raise_for_status()

    finally:
        client.close()


def ingest_document(file_path):
    """Load, split, embed and store a document."""

    # Step 1: Load document
    documents = load_document(file_path)

    # Step 2: Split document into chunks
    chunks = split_documents(documents)

    if not chunks:
        raise ValueError("No chunks were generated.")

    # Step 3: Generate embeddings and store chunks
    store_chunks(chunks)

    print("Document ingested successfully!")
    print("Total chunks stored:", len(chunks))
