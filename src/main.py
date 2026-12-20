
from src.ingestion import ingest_document
from src.generator import generate_answer
from src.vector_db import get_qdrant_client, create_collection

from src.config import DATA_DIR


def initialize_database():
    """Connect to Qdrant and create collection if needed."""

    client = get_qdrant_client()

    try:
        create_collection(client)
    finally:
        client.close()


def ingest_file():
    """Ingest a document into Qdrant."""

    file_name = input("\nEnter document filename: ").strip()

    file_path = DATA_DIR / file_name

    try:
        ingest_document(file_path)
    except Exception as e:
        print(f"Error during ingestion: {e}")


def ask_question():
    """Ask questions about uploaded documents."""

    query = input("\nEnter your question: ").strip()

    if not query:
        print("Please enter a valid question.")
        return

    try:
        answer = generate_answer(query)

        print("\nGenerated Answer:")
        print(answer)

    except Exception as e:
        print(f"Error generating answer: {e}")


def main():

    initialize_database()

    while True:

        print("\n===== DOCUMENT Q&A SYSTEM =====")
        print("1. Ingest a document")
        print("2. Ask a question")
        print("3. Exit")

        choice = input("\nEnter your choice: ").strip()

        if choice == "1":
            ingest_file()

        elif choice == "2":
            ask_question()

        elif choice == "3":
            print("Exiting application. Goodbye!")
            break

        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()