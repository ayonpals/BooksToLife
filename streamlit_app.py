"""Streamlit UI components for the RAG application."""
import streamlit as st
from typing import List, Dict, Any
import os


def init_session_state():
    """Initialize session state variables."""
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'vector_store' not in st.session_state:
        st.session_state.vector_store = None
    if 'rag_chain' not in st.session_state:
        st.session_state.rag_chain = None
    if 'document_processor' not in st.session_state:
        st.session_state.document_processor = None
    if 'uploaded_files' not in st.session_state:
        st.session_state.uploaded_files = []


def render_sidebar():
    """Render the sidebar with document upload and management."""
    with st.sidebar:
        st.header("📚 Document Management")
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Upload Documents",
            type=['pdf', 'docx', 'txt', 'md'],
            accept_multiple_files=True,
            help="Supported formats: PDF, DOCX, TXT, MD"
        )
        
        if uploaded_files:
            # Process new files
            new_files = [f for f in uploaded_files if f.name not in st.session_state.uploaded_files]
            if new_files:
                with st.spinner("Processing documents..."):
                    process_uploaded_files(new_files)
        
        # Display uploaded files
        if st.session_state.uploaded_files:
            st.subheader("📄 Uploaded Documents")
            for i, filename in enumerate(st.session_state.uploaded_files):
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.text(f"{i+1}. {filename}")
                with col2:
                    if st.button("🗑️", key=f"del_{i}", help=f"Remove {filename}"):
                        remove_document(filename)
                        st.rerun()
            
            # Clear all button
            if st.button("🗑️ Clear All Documents", type="secondary"):
                clear_all_documents()
                st.rerun()
        
        # Document stats
        if st.session_state.vector_store:
            doc_count = st.session_state.vector_store.get_document_count()
            sources = st.session_state.vector_store.get_sources()
            st.metric("Document Chunks", doc_count)
            st.metric("Unique Sources", len(sources))
        
        # Settings
        st.divider()
        st.subheader("⚙️ Settings")
        
        # Search method
        search_method = st.radio(
            "Search Method",
            ["Hybrid (BM25 + Vector)", "Vector Only", "BM25 Only"],
            index=0,
            help="Hybrid combines keyword and semantic search"
        )
        st.session_state.search_method = search_method
        
        # Top K
        top_k = st.slider("Top K Results", 1, 10, 5)
        st.session_state.top_k = top_k


def process_uploaded_files(uploaded_files):
    """Process uploaded files and add to vector store."""
    from document_processor import DocumentProcessor
    from vector_store import HybridVectorStore
    from rag_chain import RAGChain
    import tempfile
    
    # Initialize components if not already
    if st.session_state.document_processor is None:
        st.session_state.document_processor = DocumentProcessor()
    if st.session_state.vector_store is None:
        st.session_state.vector_store = HybridVectorStore()
    if st.session_state.rag_chain is None:
        st.session_state.rag_chain = RAGChain()
    
    # Save uploaded files temporarily and process
    all_chunks = []
    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        try:
            chunks = st.session_state.document_processor.process_file(tmp_path, uploaded_file.name)
            all_chunks.extend(chunks)
            st.session_state.uploaded_files.append(uploaded_file.name)
        finally:
            os.unlink(tmp_path)
    
    if all_chunks:
        st.session_state.vector_store.add_documents(all_chunks)
        st.session_state.vector_store.save()
        st.success(f"Added {len(all_chunks)} chunks from {len(uploaded_files)} document(s)")


def remove_document(filename: str):
    """Remove a document from the vector store."""
    # Note: FAISS doesn't support easy removal, so we rebuild
    # For a production app, consider using a vector DB that supports deletion
    st.warning("Document removal requires rebuilding the index. This feature is limited in the current implementation.")
    # Remove from uploaded files list
    if filename in st.session_state.uploaded_files:
        st.session_state.uploaded_files.remove(filename)


def clear_all_documents():
    """Clear all documents and reset vector store."""
    st.session_state.vector_store.clear()
    st.session_state.uploaded_files = []
    st.session_state.messages = []
    # Remove saved index
    import shutil
    from config import Config
    if os.path.exists(Config.VECTOR_STORE_PATH):
        shutil.rmtree(Config.VECTOR_STORE_PATH)
    st.success("All documents cleared!")


def render_chat_interface():
    """Render the main chat interface."""
    st.header("💬 Chat with Your Documents")
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Show sources if available
            if message["role"] == "assistant" and "sources" in message:
                with st.expander("📖 Sources"):
                    for source in message["sources"]:
                        st.markdown(f"- {source}")
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            full_response = ""
            
            # Check if documents exist
            if not st.session_state.vector_store or st.session_state.vector_store.get_document_count() == 0:
                full_response = "Please upload some documents first to start chatting."
                response_placeholder.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            else:
                # Retrieve relevant documents
                with st.spinner("Searching documents..."):
                    documents = retrieve_documents(prompt)
                
                if not documents:
                    full_response = "I couldn't find any relevant information in your documents for this question."
                    response_placeholder.markdown(full_response)
                    st.session_state.messages.append({"role": "assistant", "content": full_response, "sources": []})
                else:
                    # Stream response
                    sources = []
                    for doc in documents:
                        source = doc.metadata.get('source', 'Unknown')
                        if source not in sources:
                            sources.append(source)
                    
                    # Stream the answer
                    for chunk in st.session_state.rag_chain.stream_answer(prompt, documents):
                        full_response += chunk
                        response_placeholder.markdown(full_response + "▌")
                    
                    response_placeholder.markdown(full_response)
                    
                    # Show sources
                    with st.expander("📖 Sources"):
                        for source in sources:
                            st.markdown(f"- {source}")
                    
                    # Add to history
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": full_response,
                        "sources": sources
                    })


def retrieve_documents(query: str) -> List:
    """Retrieve documents based on search method."""
    search_method = st.session_state.get('search_method', 'Hybrid (BM25 + Vector)')
    top_k = st.session_state.get('top_k', 5)
    
    if search_method == "Hybrid (BM25 + Vector)":
        return st.session_state.vector_store.hybrid_search(query, k=top_k)
    elif search_method == "Vector Only":
        return st.session_state.vector_store.similarity_search(query, k=top_k)
    elif search_method == "BM25 Only":
        results = st.session_state.vector_store.bm25_search(query, k=top_k)
        return [doc for doc, _ in results]
    else:
        return st.session_state.vector_store.hybrid_search(query, k=top_k)


def load_existing_index():
    """Load existing vector store index on startup."""
    from vector_store import HybridVectorStore
    from rag_chain import RAGChain
    from document_processor import DocumentProcessor
    from config import Config
    
    if st.session_state.vector_store is None:
        st.session_state.vector_store = HybridVectorStore()
        if st.session_state.vector_store.load():
            st.session_state.uploaded_files = st.session_state.vector_store.get_sources()
    
    if st.session_state.rag_chain is None:
        st.session_state.rag_chain = RAGChain()
    
    if st.session_state.document_processor is None:
        st.session_state.document_processor = DocumentProcessor()