
import os
import ssl
import httpx

from dotenv import load_dotenv

from src.config import (
    BASE_DIR,
    QDRANT_URL,
    QDRANT_CA_CERT,
    COLLECTION_NAME,
    VECTOR_SIZE
)

# Load environment variables
load_dotenv(BASE_DIR / ".env")


def get_qdrant_client():
    """Create a secure HTTPX connection to Qdrant."""

    api_key = os.getenv("QDRANT_API_KEY")

    if not api_key:
        raise ValueError("QDRANT_API_KEY is missing from .env")

    ssl_context = ssl.create_default_context(
    cafile=str(QDRANT_CA_CERT)
)

    client = httpx.Client(
        base_url=QDRANT_URL,
        headers={"api-key": api_key},
        verify=ssl_context,
        timeout=30.0
    )

    return client


def create_collection(client):
    """Create the document collection if it doesn't exist."""

    response = client.get(
        f"/collections/{COLLECTION_NAME}"
    )

    if response.status_code == 200:
        print("Collection already exists!")
        return

    if response.status_code != 404:
        response.raise_for_status()

    response = client.put(
        f"/collections/{COLLECTION_NAME}",
        json={
            "vectors": {
                "size": VECTOR_SIZE,
                "distance": "Cosine"
            }
        }
    )

    response.raise_for_status()

    print("Collection created successfully!")
