import httpx

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_core.retrievers import BaseRetriever
from langchain_classic.retrievers import EnsembleRetriever


from src.config import (
    BASE_DIR,
    EMBEDDING_MODEL,
    COLLECTION_NAME
)

from src.vector_db import get_qdrant_client

# Load environment variables
load_dotenv(BASE_DIR / ".env")

def get_all_documents():
    """Fetch all stored document chunks from Qdrant. for the BM25 model , it fetches all the doc except the embedding vector , only payload. and this payload is stored in python variable , RAM"""

    client = get_qdrant_client()

    documents = []
    offset = None

    try:
        while True:

            response = client.post(
                f"/collections/{COLLECTION_NAME}/points/scroll",
                json={
                    "limit": 100,
                    "with_payload": True,
                    "with_vectors": False,
                    "offset": offset
                }
            )

            response.raise_for_status()

            data = response.json()["result"]

            points = data["points"]

            for point in points:

                payload = point.get("payload", {})

                documents.append(
                    Document(
                        page_content=payload.get("page_content", ""),
                        metadata=payload.get("metadata", {})
                    )
                )

            offset = data.get("next_page_offset")

            if offset is None:
                break

        return documents

    finally:
        client.close()

def create_bm25_retriever():
    """Create a BM25 retriever using all stored Qdrant documents."""

    documents = get_all_documents()

    if not documents:
        raise ValueError("No documents found in Qdrant.")

    bm25_retriever = BM25Retriever.from_documents(documents)

    bm25_retriever.k = 3

    return bm25_retriever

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

class QdrantDenseRetriever(BaseRetriever):

    k: int = 3

    def _get_relevant_documents(self, query: str) -> list[Document]:

        return get_relevant_documents(query, self.k)

def create_hybrid_retriever():

    bm25_retriever = create_bm25_retriever()

    dense_retriever = QdrantDenseRetriever(k=3)

    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever],
        weights=[0.5, 0.5],
        c=60
    )

    return ensemble_retriever