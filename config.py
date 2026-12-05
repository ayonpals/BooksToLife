"""Configuration settings for the RAG application."""
import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    """Application configuration."""
    
    # Groq API
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = "openai/gpt-oss-120b"  # or "llama3-70b-8192", "llama3-8b-8192"
    
    # Embedding model
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Vector store
    VECTOR_STORE_PATH = "data/vector_store"
    
    # Chunking
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    
    # Search
    TOP_K = 5
    BM25_WEIGHT = 0.5
    VECTOR_WEIGHT = 0.5
    
    # Streamlit
    PAGE_TITLE = "BooksToLife - RAG Chat"
    PAGE_ICON = "📚"
    
    @classmethod
    def validate(cls):
        """Validate required configuration."""
        if not cls.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY not found in environment variables. Please set it in .env file.")
        return True