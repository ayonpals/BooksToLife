"""Document processing module for loading and chunking documents."""
import os
from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from config import Config


class DocumentProcessor:
    """Handles document loading and chunking."""
    
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def load_document(self, file_path: str) -> List[Document]:
        """Load a document based on its file extension."""
        _, ext = os.path.splitext(file_path.lower())
        
        if ext == '.pdf':
            loader = PyPDFLoader(file_path)
        elif ext == '.docx':
            loader = Docx2txtLoader(file_path)
        elif ext in ['.txt', '.md']:
            loader = TextLoader(file_path, encoding='utf-8')
        else:
            raise ValueError(f"Unsupported file format: {ext}")
        
        documents = loader.load()
        
        # Combine all pages into a single document to ensure overlap works across pages
        if len(documents) > 1:
            combined_content = "\n\n".join([doc.page_content for doc in documents])
            combined_metadata = documents[0].metadata.copy()
            combined_metadata['page_count'] = len(documents)
            return [Document(page_content=combined_content, metadata=combined_metadata)]
        
        return documents
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks."""
        return self.text_splitter.split_documents(documents)
    
    def process_file(self, file_path: str, source_name: str = None) -> List[Document]:
        """Process a single file and return chunked documents with metadata."""
        documents = self.load_document(file_path)
        
        # Add source metadata
        for doc in documents:
            doc.metadata['source'] = source_name or os.path.basename(file_path)
            doc.metadata['file_path'] = file_path
        
        chunks = self.chunk_documents(documents)
        
        # Add chunk_index metadata for upsert identification
        for i, chunk in enumerate(chunks):
            chunk.metadata['chunk_index'] = i
        
        return chunks
    
    def process_files(self, file_paths: List[str]) -> List[Document]:
        """Process multiple files."""
        all_chunks = []
        for file_path in file_paths:
            chunks = self.process_file(file_path)
            all_chunks.extend(chunks)
        return all_chunks