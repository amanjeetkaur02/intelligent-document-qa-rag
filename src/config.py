
from pathlib import Path
# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Generation configuration
GENERATION_MODEL = "gemini-3.5-flash-lite"


# Embedding configuration
EMBEDDING_MODEL = "gemini-embedding-001"
VECTOR_SIZE = 3072

# Qdrant collection configuration
COLLECTION_NAME = "document_chunks"

# Qdrant server configuration
QDRANT_URL = "https://localhost:6333"

QDRANT_CA_CERT = (
    Path.home() / "AppData" / "Local" / "mkcert" / "rootCA.pem"
)

# Text splitting configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200