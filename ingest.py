"""
PDF ingestion module for RAG pipeline.
Handles PDF loading, text splitting, embedding, and storage in Chroma.
Uses Google Gemini embeddings.
"""

import os
from pathlib import Path

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader, PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
import google.generativeai as genai

# Configuration
CHROMA_DB_DIR = "./vectorstore/chroma_db"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
GEMINI_API_KEY = None


def configure_gemini():
    """Configure Gemini API with the API key from environment or Streamlit secrets."""
    global GEMINI_API_KEY
    try:
        GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
    except (KeyError, AttributeError):
        GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    if GEMINI_API_KEY:
        genai.configure(api_key=GEMINI_API_KEY)


def load_pdf(pdf_path: str, use_plumber: bool = False) -> list[Document]:
    """
    Load a PDF file and extract text as documents.
    
    Args:
        pdf_path: Path to the PDF file
        use_plumber: Use pdfplumber instead of pypdf
    
    Returns:
        List of langchain Document objects
    """
    if use_plumber:
        loader = PDFPlumberLoader(pdf_path)
    else:
        loader = PyPDFLoader(pdf_path)
    
    return loader.load()


def split_text(documents: list[Document], chunk_size: int = CHUNK_SIZE, 
               chunk_overlap: int = CHUNK_OVERLAP) -> list[Document]:
    """
    Split documents into smaller chunks for embedding.
    
    Args:
        documents: List of documents to split
        chunk_size: Maximum size of each chunk
        chunk_overlap: Overlap between chunks
    
    Returns:
        List of chunked documents
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    return text_splitter.split_documents(documents)


class GeminiEmbeddings:
    """
    Custom embeddings class using Google Gemini embedding models.
    """
    
    def __init__(self, model: str = "models/gemini-embedding-001"):
        self.model = model
        configure_gemini()
    
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of documents."""
        embeddings = []
        for text in texts:
            result = genai.embed_content(
                model=self.model,
                content=text,
                task_type="RETRIEVAL_DOCUMENT"
            )
            embeddings.append(result["embedding"])
        return embeddings
    
    def embed_query(self, text: str) -> list[float]:
        """Embed a query text."""
        result = genai.embed_content(
            model=self.model,
            content=text,
            task_type="RETRIEVAL_QUERY"
        )
        return result["embedding"]
    
    def __call__(self, texts: list[str]) -> list[list[float]]:
        """Alias for embed_documents."""
        return self.embed_documents(texts)


def create_embeddings():
    """
    Create the Gemini embeddings model.
    
    Returns:
        GeminiEmbeddings instance
    """
    return GeminiEmbeddings()


def store_in_chroma(documents: list[Document], embeddings, 
                    persist_directory: str = CHROMA_DB_DIR) -> Chroma:
    """
    Store documents and embeddings in Chroma vectorstore.
    
    Args:
        documents: List of chunked documents
        embeddings: Embeddings model
        persist_directory: Directory to store Chroma data
    
    Returns:
        Chroma vectorstore instance
    """
    # Clear existing database for fresh ingestion
    if os.path.exists(persist_directory):
        import shutil
        shutil.rmtree(persist_directory)
    
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    
    return vectorstore


def ingest_pdf(pdf_path: str, use_plumber: bool = False) -> dict:
    """
    Main ingestion pipeline: load PDF -> split -> embed -> store.
    
    Args:
        pdf_path: Path to the PDF file
        use_plumber: Use pdfplumber loader
    
    Returns:
        Dictionary with ingestion stats
    """
    # Configure Gemini
    configure_gemini()
    
    # Load PDF
    st.info("📄 Loading PDF...")
    documents = load_pdf(pdf_path, use_plumber)
    
    # Split text
    st.info("✂️ Splitting text into chunks...")
    chunks = split_text(documents)
    
    # Create embeddings
    st.info("🧠 Creating embeddings...")
    embeddings = create_embeddings()
    
    # Store in Chroma
    st.info("💾 Storing in vector database...")
    vectorstore = store_in_chroma(chunks, embeddings)
    
    return {
        "num_documents": len(documents),
        "num_chunks": len(chunks),
        "vectorstore": vectorstore
    }


@st.cache_resource
def load_vectorstore(persist_directory: str = CHROMA_DB_DIR):
    """
    Load existing Chroma vectorstore from disk.
    Cached to avoid reloading on every interaction.
    
    Args:
        persist_directory: Directory containing Chroma data
    
    Returns:
        Chroma vectorstore or None if not found
    """
    if not os.path.exists(persist_directory):
        return None
    
    embeddings = create_embeddings()
    return Chroma(persist_directory=persist_directory, embedding_function=embeddings)


def retrieve_context(query: str, vectorstore: Chroma, k: int = 4) -> list:
    """
    Retrieve top-k matching chunks for a query.
    
    Args:
        query: User's question
        vectorstore: Chroma vectorstore
        k: Number of chunks to retrieve
    
    Returns:
        List of relevant document chunks
    """
    return vectorstore.similarity_search(query, k=k)
