"""
Streamlit RAG Chatbot - Main Application
Upload a PDF, ask questions, get AI-powered answers with context from the document.
Uses Google Gemini for embeddings and LLM.
"""

import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

import google.generativeai as genai
from ingest import (
    ingest_pdf,
    load_vectorstore,
    retrieve_context,
    configure_gemini,
    CHROMA_DB_DIR
)

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📚",
    layout="wide"
)

# Initialize Gemini
configure_gemini()


def format_context(docs: list) -> str:
    """
    Format retrieved documents into a context string for the LLM.
    
    Args:
        docs: List of langchain Document objects
    
    Returns:
        Formatted context string
    """
    context_parts = []
    for i, doc in enumerate(docs, 1):
        context_parts.append(f"[Document {i}]\n{doc.page_content}")
    return "\n\n".join(context_parts)


def generate_answer(context: str, question: str) -> str:
    """
    Generate an answer using Google Gemini with RAG context.
    
    Args:
        context: Retrieved context from the PDF
        question: User's question
    
    Returns:
        AI-generated answer
    """
    prompt = f"""You are a helpful assistant answering questions based on the provided context from a PDF document.

Context from the document:
{context}

Question: {question}

Instructions:
- Answer based only on the context provided above
- If the context doesn't contain enough information to answer, say so
- Be concise and helpful
- Cite relevant parts from the context when appropriate

Answer:"""

    model = genai.GenerativeModel("models/gemini-2.5-flash")
    response = model.generate_content(prompt)
    
    return response.text


def init_session_state():
    """Initialize Streamlit session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pdf_uploaded" not in st.session_state:
        st.session_state.pdf_uploaded = False
    if "vectorstore_loaded" not in st.session_state:
        st.session_state.vectorstore_loaded = None


def main():
    init_session_state()
    
    # Header
    st.title("📚 PDF RAG Chatbot")
    st.markdown("Upload a PDF and ask questions about its content using AI.")
    
    # Sidebar for PDF upload
    with st.sidebar:
        st.header("📄 Upload PDF")
        st.write("Upload a PDF document to start asking questions.")
        
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type=["pdf"],
            help="Upload a PDF file to process and query"
        )
        
        if uploaded_file is not None:
            if st.button("🔄 Process PDF", type="primary"):
                with st.spinner("Processing PDF... This may take a moment."):
                    # Save uploaded file temporarily
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name
                    
                    try:
                        # Ingest the PDF
                        result = ingest_pdf(tmp_path)
                        st.session_state.pdf_uploaded = True
                        st.session_state.vectorstore_loaded = result["vectorstore"]
                        
                        st.success(f"✅ PDF processed successfully!")
                        st.info(f"📊 Documents: {result['num_documents']}, Chunks: {result['num_chunks']}")
                    except Exception as e:
                        st.error(f"❌ Error processing PDF: {str(e)}")
                    finally:
                        # Clean up temp file
                        os.unlink(tmp_path)
        
        # Show status
        if st.session_state.pdf_uploaded:
            st.success("✅ PDF ready for queries!")
        else:
            st.info("⬆️ Upload a PDF to begin")
    
    # Main chat area
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Chat container
        chat_container = st.container()
        
        with chat_container:
            # Display chat history
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
        
        # Chat input
        if prompt := st.chat_input("Ask a question about the PDF..."):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Check if PDF is uploaded
            if not st.session_state.pdf_uploaded:
                with st.chat_message("assistant"):
                    st.warning("⚠️ Please upload a PDF first using the sidebar.")
                return
            
            # Get vectorstore
            vectorstore = st.session_state.vectorstore_loaded
            if vectorstore is None:
                vectorstore = load_vectorstore(CHROMA_DB_DIR)
            
            if vectorstore is None:
                with st.chat_message("assistant"):
                    st.error("❌ Vector store not found. Please re-upload the PDF.")
                return
            
            # Retrieve context
            with st.spinner("🔍 Searching document..."):
                relevant_docs = retrieve_context(prompt, vectorstore, k=4)
            
            if not relevant_docs:
                with st.chat_message("assistant"):
                    st.info("No relevant information found in the document.")
                return
            
            # Generate answer
            with st.spinner("🤖 Generating answer..."):
                context = format_context(relevant_docs)
                answer = generate_answer(context, prompt)
            
            # Display assistant response
            st.session_state.messages.append({"role": "assistant", "content": answer})
            with st.chat_message("assistant"):
                st.markdown(answer)
            
            # Show context used (expandable)
            with st.expander("📑 View retrieved context"):
                for i, doc in enumerate(relevant_docs, 1):
                    st.markdown(f"**Chunk {i}:**\n{doc.page_content[:500]}...")
                    st.divider()
    
    with col2:
        # Info panel
        st.subheader("ℹ️ About")
        st.info("""
        This RAG chatbot:
        1. Processes your PDF document
        2. Creates semantic embeddings
        3. Retrieves relevant chunks
        4. Generates AI answers
        """)
        
        if st.session_state.messages:
            if st.button("🗑️ Clear Chat"):
                st.session_state.messages = []
                st.rerun()


if __name__ == "__main__":
    main()
