
import httpx

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document

from src.config import (
    BASE_DIR,
    EMBEDDING_MODEL,
    COLLECTION_NAME
)

from src.vector_db import get_qdrant_client


# Load environment variables
load_dotenv(BASE_DIR / ".env")


def get_relevant_documents(query, k=3):
    """Retrieve the most relevant document chunks from Qdrant."""

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    # Step 1: Convert user query into an embedding
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL
    )

    query_vector = embeddings.embed_query(query)

    # Step 2: Connect to Qdrant
    client = get_qdrant_client()

    try:
        # Step 3: Search for similar vectors
        response = client.post(
            f"/collections/{COLLECTION_NAME}/points/search",
            json={
                "vector": query_vector,
                "limit": k,
                "with_payload": True
            }
        )

        response.raise_for_status()

        results = response.json()["result"]

        # Step 4: Convert results into LangChain Documents
        documents = []

        for result in results:

            payload = result.get("payload", {})

            documents.append(
                Document(
                    page_content=payload.get("page_content", ""),
                    metadata=payload.get("metadata", {})
                )
            )

        return documents

    finally:
        client.close()