from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

from src.config import BASE_DIR, GENERATION_MODEL
from src.retriever import create_hybrid_retriever


# Load environment variables
load_dotenv(BASE_DIR / ".env")


def generate_answer(query):
    """Generate an answer using retrieved document context."""

    # Step 1: Retrieve relevant documents
    hybrid_retriever = create_hybrid_retriever()
    documents = hybrid_retriever.invoke(query)

    if not documents:
        return "I couldn't find relevant information in the uploaded documents."

    # Step 2: Combine retrieved chunks into context
    context = "\n\n".join(
        document.page_content for document in documents
    )

    # Step 3: Create the prompt template
    prompt = ChatPromptTemplate.from_template(
        """
        You are a document-based question-answering assistant.

        Answer the user's question using ONLY the provided context.

        If the answer is not available in the context,
        clearly say that the information is not available
        in the uploaded documents.

        Context:
        {context}

        Question:
        {question}

        Answer:
        """
    )

    # Step 4: Initialize Gemini
    llm = ChatGoogleGenerativeAI(
        model=GENERATION_MODEL
    )

    # Step 5: Create the final prompt
    messages = prompt.format_messages(
        context=context,
        question=query
    )

    # Step 6: Generate the answer
    response = llm.invoke(messages)

    return response.text
