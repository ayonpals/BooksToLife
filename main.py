"""Main entry point for the BooksToLife RAG application."""
import streamlit as st
from config import Config
from streamlit_app import init_session_state, render_sidebar, render_chat_interface, load_existing_index


def main():
    """Main application function."""
    # Page configuration
    st.set_page_config(
        page_title=Config.PAGE_TITLE,
        page_icon=Config.PAGE_ICON,
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Validate configuration
    try:
        Config.validate()
    except ValueError as e:
        st.error(str(e))
        st.info("Please create a `.env` file with your `GROQ_API_KEY`. See `.env.example` for reference.")
        st.stop()
    
    # Initialize session state
    init_session_state()
    
    # Load existing index if available
    load_existing_index()
    
    # Custom CSS
    st.markdown("""
        <style>
        .stChatMessage {
            padding: 1rem;
            border-radius: 0.5rem;
        }
        .stExpander {
            border: 1px solid #e0e0e0;
            border-radius: 0.5rem;
        }
        .source-citation {
            background-color: #f0f2f6;
            padding: 0.25rem 0.5rem;
            border-radius: 0.25rem;
            font-size: 0.875rem;
        }
        </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.title(f"{Config.PAGE_ICON} {Config.PAGE_TITLE}")
    st.caption("Chat with your documents using hybrid search (BM25 + Vector) and Groq LLM")
    
    # Render sidebar
    render_sidebar()
    
    # Render main chat interface
    render_chat_interface()


if __name__ == "__main__":
    main()