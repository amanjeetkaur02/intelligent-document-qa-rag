# Intelligent Document Q&A System using RAG

An intelligent document question-answering system that allows users to upload and query documents using Retrieval-Augmented Generation (RAG).

The system processes documents, splits them into smaller chunks, generates embeddings, and stores them in a Qdrant vector database. When a user asks a question, the system retrieves relevant document chunks and uses Google's Gemini model to generate a context-aware response.

## Features

- Document ingestion from PDF, DOCX, TXT, and Markdown files.
- Text splitting using Recursive Character Text Splitter.
- Semantic embeddings using Google's Gemini Embedding model.
- Vector storage and similarity search using Qdrant.
- Context-aware answer generation using Gemini.
- Interactive question-answering through a terminal interface.

## Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| LLM Framework | LangChain |
| Embedding Model | Google Gemini Embedding |
| Generative Model | Google Gemini |
| Vector Database | Qdrant |
| API Communication | HTTPX |
| Containerization | Docker |
| Environment Management | Python Virtual Environment |

## System Architecture

The system follows a Retrieval-Augmented Generation (RAG) pipeline.

### Document Ingestion Pipeline

1. Load documents from the data directory.
2. Extract text from supported document formats.
3. Split documents into smaller chunks using RecursiveCharacterTextSplitter.
4. Generate vector embeddings for each chunk.
5. Store embeddings and associated metadata in Qdrant.

### Question Answering Pipeline

1. Accept a user's question.
2. Convert the question into an embedding using Gemini.
3. Perform similarity search in Qdrant.
4. Retrieve the most relevant document chunks.
5. Pass the retrieved context and question to Gemini.
6. Generate a context-aware answer.

## Project Structure

```text
intelligent-document-qa-rag/
│
├── src/
│   ├── __init__.py
│   ├── config.py          # Configuration and environment variables
│   ├── ingestion.py       # Document loading and text extraction
│   ├── text_splitter.py   # Splitting documents into chunks
│   ├── vector_db.py       # Qdrant vector database operations
│   ├── retriever.py       # Semantic similarity search
│   ├── generator.py       # Context-aware answer generation
│   └── main.py            # Application entry point
│
├── data/                  # Place your documents here
├── certs/                 # Local TLS certificates (not committed)
├── docker-compose.yml     # Qdrant Docker configuration
├── requirements.txt       # Python dependencies
├── .gitignore
└── README.md
```

## Running the Application

1. Place your PDF, DOCX, TXT, or Markdown documents inside the `data/` directory.
2. Make sure the Qdrant service is running.
3. Run the application:

```bash
python -m src.main
```

4. Follow the terminal instructions to ingest documents and ask questions.
5. Type `exit` to quit the application.
