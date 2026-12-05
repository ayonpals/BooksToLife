# BooksToLife - RAG Chat Application

A modular RAG (Retrieval-Augmented Generation) application with a NotebookLM-style interface. Chat with your documents using hybrid search (BM25 + Vector) and Groq LLM.

## Features

- 📚 **Document Upload**: Support for PDF, DOCX, TXT, and MD files
- 🔍 **Hybrid Search**: Combines BM25 keyword search with vector semantic search
- 💬 **Chat Interface**: NotebookLM-style chat with source citations
- 📖 **Source References**: Every answer shows which documents were used
- ⚡ **Fast Inference**: Powered by Groq's ultra-fast LLM inference
- 💾 **Persistent Storage**: Vector index saved to disk for quick reloads

## Architecture

```
BooksToLife/
├── main.py                 # Entry point - starts Streamlit server
├── config.py               # Configuration management
├── document_processor.py   # Document loading & chunking
├── vector_store.py         # Hybrid search (FAISS + BM25)
├── rag_chain.py            # RAG chain with Groq LLM
├── streamlit_app.py        # Streamlit UI components
├── requirements.txt        # Python dependencies
├── .env.example           # Environment variable template
└── data/                  # Vector store persistence (auto-created)
```

## Setup

1. **Clone/Navigate to the project directory**
   ```bash
   cd BooksToLife
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and add your Groq API key:
   ```
   GROQ_API_KEY=your_actual_groq_api_key_here
   ```
   Get your API key from [Groq Console](https://console.groq.com/keys)

5. **Run the application**
   ```bash
   streamlit run main.py
   ```

## Usage

1. **Upload Documents**: Use the sidebar to upload PDF, DOCX, TXT, or MD files
2. **Ask Questions**: Type questions in the chat interface
3. **View Sources**: Expand the "Sources" section under each answer to see which documents were referenced
4. **Adjust Search**: Use the sidebar settings to change search method (Hybrid/Vector/BM25) and number of results

## Search Methods

- **Hybrid (BM25 + Vector)**: Best of both worlds - combines keyword matching with semantic understanding
- **Vector Only**: Pure semantic search using embeddings
- **BM25 Only**: Traditional keyword-based search

## Configuration

Key settings in `config.py`:
- `GROQ_MODEL`: Choose from `mixtral-8x7b-32768`, `llama3-70b-8192`, `llama3-8b-8192`
- `CHUNK_SIZE` / `CHUNK_OVERLAP`: Document chunking parameters
- `TOP_K`: Number of documents to retrieve
- `BM25_WEIGHT` / `VECTOR_WEIGHT`: Hybrid search weighting

## Requirements

- Python 3.9+
- Groq API key (free tier available)

## License

MIT