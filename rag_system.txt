import os
import sys
import argparse
from dotenv import load_dotenv

# Check dependencies with user-friendly error message
missing_deps = []
try:
    import pdfplumber
except ImportError:
    missing_deps.append("pdfplumber")

try:
    import langchain
    import langchain_community
    import langchain_chroma
    import langchain_groq
    import langchain_huggingface
except ImportError:
    missing_deps.append("langchain and its integration packages (langchain-community, langchain-chroma, langchain-groq, langchain-huggingface)")

try:
    import chromadb
except ImportError:
    missing_deps.append("chromadb")

try:
    import sentence_transformers
except ImportError:
    missing_deps.append("sentence-transformers")

if missing_deps:
    print("❌ Error: Some required python libraries are not installed.")
    print("Missing packages:")
    for dep in missing_deps:
        print(f"  - {dep}")
    print("\nPlease run the following command to install all dependencies:")
    print("  pip install -r requirements.txt")
    sys.exit(1)

# Import LangChain components
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Directory to save Chroma DB
DB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
# Multilingual embedding model best suited for Hindi + English
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"


def extract_text_from_pdf(pdf_path: str):
    """
    Extracts text page-by-page from the PDF using pdfplumber.
    pdfplumber excels at extracting Hindi text accurately while preserving layouts.
    """
    print(f"\n📄 Accessing PDF file: {pdf_path}")
    if not os.path.exists(pdf_path):
        print(f"❌ Error: PDF file not found at '{pdf_path}'.")
        print("Please ensure your reasoning book PDF is placed in the project folder.")
        sys.exit(1)

    pages_content = []
    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        print(f"📖 PDF loaded successfully. Total pages: {total_pages}")
        print("⏳ Extracting text (this may take a few moments depending on the size)...")
        
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text and text.strip():
                pages_content.append({
                    "text": text,
                    "metadata": {
                        "source": os.path.basename(pdf_path),
                        "page": i + 1
                    }
                })
            
            # Print extraction progress
            if (i + 1) % 25 == 0 or (i + 1) == total_pages:
                print(f"   Processed page {i + 1}/{total_pages}...")

    print(f"✅ Text extraction complete. Successfully read {len(pages_content)} pages.")
    return pages_content


def prepare_documents(pages_content):
    """Converts raw page content and metadata into LangChain Document objects."""
    return [
        Document(page_content=item["text"], metadata=item["metadata"])
        for item in pages_content
    ]


def chunk_documents(documents, chunk_size=500, chunk_overlap=50):
    """
    Chunks documents using recursive character splitting.
    Hindi characters and accents are preserved correctly.
    """
    print(f"\n✂️ Chunking text (chunk_size={chunk_size}, chunk_overlap={chunk_overlap})...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    print(f"✅ Created {len(chunks)} text chunks.")
    return chunks


def get_embeddings():
    """Initializes and returns the HuggingFace Multilingual Embedding Model."""
    print(f"\n🔢 Loading Hugging Face Embedding model: {EMBEDDING_MODEL_NAME}")
    print("⏳ (Note: The model will be downloaded automatically on first execution)...")
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={'device': 'cpu'}  # Default to CPU for maximum compatibility
        )
        return embeddings
    except Exception as e:
        print(f"❌ Error loading embedding model: {e}")
        sys.exit(1)


def ingest_pdf(pdf_path: str):
    """Orchestrates PDF ingestion: loading, chunking, embedding, and storing in Chroma DB."""
    # 1. Extract text page by page
    pages_content = extract_text_from_pdf(pdf_path)
    if not pages_content:
        print("❌ Error: No text could be extracted from the PDF. Ingestion failed.")
        return

    # 2. Build LangChain documents
    docs = prepare_documents(pages_content)

    # 3. Chunk documents
    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=50)

    # 4. Load multilingual embedding model
    embeddings = get_embeddings()

    # 5. Store in Chroma Vector Store
    print(f"\n📥 Creating and populating vector store in '{DB_DIR}'...")
    try:
        # Chroma handles local persistence automatically in the directory specified
        db = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=DB_DIR
        )
        print("✅ Vector database saved successfully.")
        print("🚀 System is now ready for questions! Run 'python rag_system.py chat' or 'python rag_system.py query \"<question>\"'.")
    except Exception as e:
        print(f"❌ Error creating Vector Database: {e}")
        sys.exit(1)


def get_retriever():
    """Loads existing Chroma vector store and returns a retriever."""
    if not os.path.exists(DB_DIR) or not os.listdir(DB_DIR):
        print("\n❌ Error: Vector database not found.")
        print("Please run the ingestion process first using:")
        print("   python rag_system.py ingest")
        sys.exit(1)
        
    embeddings = get_embeddings()
    db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    # Retrieve top 4 most relevant chunks
    # Retrieve more relevant chunks using MMR
return db.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 8,
    }
)

def query_rag(query_text: str):
    """Queries the RAG system with a single question and outputs the formatted result."""
    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key or api_key == "your_groq_api_key_here":
        print("\n❌ Error: GROQ_API_KEY environment variable is not set.")
        print("Please add your key to the '.env' file in the project directory.")
        sys.exit(1)

    retriever = get_retriever()

    MODEL_NAME = "llama-3.1-8b-instant"
    print("\nInitializing Groq LLM ({MODEL_NAME})...")
    llm = ChatGroq(
        model_name="llama-3.1-8b-instant",
        temperature=0.0,  # Set temperature to 0 for maximum factual accuracy
        groq_api_key=api_key
    )

    # Custom prompt ensuring LLM relies *only* on context and matches question language
    prompt_template = """You are a helpful assistant specialized in answering questions about Reasoning.
Use the following retrieved context from the PDF book to answer the question.
If you do not know the answer or if the answer is not present in the context, say exactly:
"मुझे माफ करें, इस प्रश्न का उत्तर प्रदान की गई पुस्तक में नहीं मिला।" (or in English if the question is in English: "I am sorry, the answer to this question was not found in the provided book.") and DO NOT try to make up or hallucinate an answer.
Answer the question in the same language (Hindi or English) in which it was asked. Keep the answer accurate, clear, and concise.

Context:
{context}

Question: {question}

Answer:"""

    prompt = ChatPromptTemplate.from_template(prompt_template)

    # Format documents with page number labels
    def format_docs(docs):
        formatted = []
        for i, doc in enumerate(docs):
            page_num = doc.metadata.get("page", "Unknown")
            formatted.append(f"[Page {page_num}]:\n{doc.page_content}")
        return "\n\n".join(formatted)

    print("🔍 Querying vector database for relevant content...")
    retrieved_docs = retriever.invoke(query_text)
    
    if not retrieved_docs:
        print("⚠️ No relevant chunks found in the database.")
        context_str = ""
    else:
        context_str = format_docs(retrieved_docs)

    # Setup the pipeline chain using LCEL
    chain = (
        {"context": lambda x: context_str, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    print("⚡ Generating answer...")
    answer = chain.invoke(query_text)

    # Display Response
    print("\n" + "="*70)
    print(f"❓ Question: {query_text}")
    print("="*70)
    print(f"💡 Answer:\n{answer}")
    print("="*70)
    
    if retrieved_docs:
        pages = sorted(list(set(doc.metadata.get("page", "Unknown") for doc in retrieved_docs)))
        print(f"📚 Retrieved sources from page(s): {', '.join(map(str, pages))}")
    print("="*70 + "\n")
    return answer


def interactive_chat():
    """Starts a fluid interactive command-line session for Q&A."""
    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key or api_key == "your_groq_api_key_here":
        print("\n❌ Error: GROQ_API_KEY environment variable is not set.")
        print("Please add your key to the '.env' file in the project directory.")
        sys.exit(1)

    retriever = get_retriever()
    MODEL_NAME = "llama-3.1-8b-instant"
    print("\nInitializing Groq LLM ({MODEL_NAME})...")
    
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.0,
        groq_api_key=api_key
    )

    prompt_template = """You are a helpful assistant specialized in answering questions about Reasoning.
Use the following retrieved context from the PDF book to answer the question.
If you do not know the answer or if the answer is not present in the context, say exactly:
"मुझे माफ करें, इस प्रश्न का उत्तर प्रदान की गई पुस्तक में नहीं मिला।" (or in English if the question is in English: "I am sorry, the answer to this question was not found in the provided book.") and DO NOT try to make up or hallucinate an answer.
Answer the question in the same language (Hindi or English) in which it was asked. Keep the answer accurate, clear, and concise.

Context:
{context}

Question: {question}

Answer:"""
    
    prompt = ChatPromptTemplate.from_template(prompt_template)

    def format_docs(docs):
        return "\n\n".join([f"[Page {doc.metadata.get('page', 'Unknown')}]: {doc.page_content}" for doc in docs])

    print("\n📖 Entering Interactive Chat Mode...")
    print("Type your question below and press Enter.")
    print("Type 'exit' or 'quit' to end the session.")
    print("-" * 70)

    while True:
        try:
            query_text = input("\n👤 Ask: ").strip()
            if not query_text:
                continue
            if query_text.lower() in ['exit', 'quit']:
                print("👋 Exiting chat session. Goodbye!")
                break

            print("🔍 Searching database and generating answer...")
            retrieved_docs = retriever.invoke(query_text)
            context_str = format_docs(retrieved_docs)

            chain = (
                {"context": lambda x: context_str, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
            )

            answer = chain.invoke(query_text)
            print(f"💡 Answer: {answer}")
            
            if retrieved_docs:
                pages = sorted(list(set(doc.metadata.get("page", "Unknown") for doc in retrieved_docs)))
                print(f"📌 [Sources: Page {', '.join(map(str, pages))}]")

        except KeyboardInterrupt:
            print("\n👋 Exiting chat session. Goodbye!")
            break
        except Exception as e:
            print(f"❌ An error occurred: {e}")


def main():
    parser = argparse.ArgumentParser(description="Hindi Reasoning Book RAG CLI System")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Process and index PDF into Chroma DB")
    ingest_parser.add_argument(
        "--pdf", 
        type=str, 
        default="Reasoning_Book_in_Hindi.pdf", 
        help="Path to the PDF reasoning book (default: Reasoning_Book_in_Hindi.pdf)"
    )

    # Query command
    query_parser = subparsers.add_parser("query", help="Query a single question")
    query_parser.add_argument("question", type=str, help="The reasoning question to answer")

    # Chat command
    subparsers.add_parser("chat", help="Start an interactive Q&A session")

    args = parser.parse_args()

    if args.command == "ingest":
        ingest_pdf(args.pdf)
    elif args.command == "query":
        query_rag(args.question)
    elif args.command == "chat":
        interactive_chat()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
