"""Vector store module with hybrid search (BM25 + Vector)."""
import os
import pickle
import hashlib
from typing import List, Dict, Any, Tuple
import numpy as np
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from config import Config


class HybridVectorStore:
    """Hybrid search combining BM25 and vector similarity."""
    
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=Config.EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        self.vector_store = None
        self.bm25 = None
        self.documents = []
        self.document_texts = []
        self._doc_id_map = {}  # Maps doc_id -> index in self.documents
    
    def _generate_doc_id(self, doc: Document) -> str:
        """Generate a consistent unique ID for a document based on source and content."""
        source = doc.metadata.get('source', 'unknown')
        chunk_index = doc.metadata.get('chunk_index', 0)
        content_hash = hashlib.md5(doc.page_content.encode()).hexdigest()[:8]
        return f"{source}_{chunk_index}_{content_hash}"
    
    def _get_existing_ids(self) -> set:
        """Get set of existing document IDs in the vector store."""
        if self.vector_store is None:
            return set()
        try:
            # Get all documents from Chroma
            results = self.vector_store.get()
            return set(results.get('ids', []))
        except Exception:
            return set()
    
    def add_documents(self, documents: List[Document]):
        """Add documents to both vector store and BM25 index.
        
        Uses upsert logic: if a document with the same ID exists, it's updated.
        """
        if not documents:
            return
        
        # Generate IDs for new documents
        doc_ids = [self._generate_doc_id(doc) for doc in documents]
        
        # Check which documents already exist
        existing_ids = self._get_existing_ids()
        new_docs = []
        new_ids = []
        update_docs = []
        update_ids = []
        
        for doc, doc_id in zip(documents, doc_ids):
            if doc_id in existing_ids:
                update_docs.append(doc)
                update_ids.append(doc_id)
            else:
                new_docs.append(doc)
                new_ids.append(doc_id)
        
        # Update BM25 index - rebuild with all documents (including updates)
        # First, remove any existing documents with same source/chunk
        self._remove_docs_by_ids(update_ids)
        
        # Add all documents to internal storage
        all_new_docs = new_docs + update_docs
        all_new_ids = new_ids + update_ids
        
        new_texts = [doc.page_content for doc in all_new_docs]
        self.document_texts.extend(new_texts)
        self.documents.extend(all_new_docs)
        
        # Update doc_id_map
        for i, doc_id in enumerate(all_new_ids):
            self._doc_id_map[doc_id] = len(self.documents) - len(all_new_docs) + i
        
        # Rebuild BM25 index
        tokenized_corpus = [text.split() for text in self.document_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)
        
        # Create or update vector store
        if self.vector_store is None:
            self.vector_store = Chroma.from_documents(
                all_new_docs, 
                self.embeddings,
                persist_directory=Config.VECTOR_STORE_PATH,
                ids=all_new_ids
            )
        else:
            # Delete existing documents that are being updated
            if update_ids:
                self.vector_store.delete(ids=update_ids)
            # Add new and updated documents
            if all_new_docs:
                self.vector_store.add_documents(all_new_docs, ids=all_new_ids)
    
    def _remove_docs_by_ids(self, doc_ids: List[str]):
        """Remove documents from internal storage by their IDs."""
        # Find indices to remove
        indices_to_remove = []
        for doc_id in doc_ids:
            if doc_id in self._doc_id_map:
                indices_to_remove.append(self._doc_id_map[doc_id])
        
        # Remove in reverse order to maintain indices
        for idx in sorted(indices_to_remove, reverse=True):
            if idx < len(self.documents):
                self.documents.pop(idx)
                self.document_texts.pop(idx)
        
        # Rebuild doc_id_map
        self._doc_id_map = {}
        for i, doc in enumerate(self.documents):
            doc_id = self._generate_doc_id(doc)
            self._doc_id_map[doc_id] = i
    
    def similarity_search(self, query: str, k: int = None) -> List[Document]:
        """Vector similarity search."""
        if self.vector_store is None:
            return []
        k = k or Config.TOP_K
        return self.vector_store.similarity_search(query, k=k)
    
    def bm25_search(self, query: str, k: int = None) -> List[Tuple[Document, float]]:
        """BM25 keyword search."""
        if self.bm25 is None or not self.documents:
            return []
        k = k or Config.TOP_K
        tokenized_query = query.split()
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:k]
        return [(self.documents[i], scores[i]) for i in top_indices if scores[i] > 0]
    
    def hybrid_search(self, query: str, k: int = None, rrf_k: int = 60) -> List[Document]:
        """Hybrid search combining BM25 and vector similarity using Reciprocal Rank Fusion (RRF).
        
        RRF formula: score = sum(1 / (k + rank)) for each retrieval system
        where k is a constant (typically 60) and rank is the 1-based position in results.
        """
        k = k or Config.TOP_K
        
        # Get results from both methods (fetch more for better fusion)
        vector_results = self.similarity_search(query, k=k * 3)
        bm25_results = self.bm25_search(query, k=k * 3)
        
        # RRF scoring
        rrf_scores = {}
        
        # Vector results - rank based on position
        for rank, doc in enumerate(vector_results, 1):
            doc_id = id(doc)
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (rrf_k + rank)
        
        # BM25 results - rank based on position
        for rank, (doc, _) in enumerate(bm25_results, 1):
            doc_id = id(doc)
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1.0 / (rrf_k + rank)
        
        # Sort by RRF score (higher is better)
        sorted_docs = sorted(
            [(doc, rrf_scores[id(doc)]) for doc in self.documents if id(doc) in rrf_scores],
            key=lambda x: x[1],
            reverse=True
        )
        
        return [doc for doc, _ in sorted_docs[:k]]
    
    def save(self, path: str = None):
        """Save vector store and BM25 index to disk."""
        path = path or Config.VECTOR_STORE_PATH
        os.makedirs(path, exist_ok=True)
        
        # Chroma persists automatically when persist_directory is set
        # Save BM25 and documents
        with open(os.path.join(path, 'bm25_index.pkl'), 'wb') as f:
            pickle.dump({
                'bm25': self.bm25,
                'documents': self.documents,
                'document_texts': self.document_texts
            }, f)
    
    def load(self, path: str = None) -> bool:
        """Load vector store and BM25 index from disk."""
        path = path or Config.VECTOR_STORE_PATH
        
        # Load Chroma
        if os.path.exists(path) and os.listdir(path):
            self.vector_store = Chroma(
                persist_directory=path,
                embedding_function=self.embeddings
            )
        
        # Load BM25
        bm25_path = os.path.join(path, 'bm25_index.pkl')
        if os.path.exists(bm25_path):
            with open(bm25_path, 'rb') as f:
                data = pickle.load(f)
                self.bm25 = data['bm25']
                self.documents = data['documents']
                self.document_texts = data['document_texts']
                return True
        
        return False
    
    def clear(self):
        """Clear all data."""
        self.vector_store = None
        self.bm25 = None
        self.documents = []
        self.document_texts = []
    
    def get_document_count(self) -> int:
        """Get total number of document chunks."""
        return len(self.documents)
    
    def get_sources(self) -> List[str]:
        """Get unique source names."""
        sources = set()
        for doc in self.documents:
            if 'source' in doc.metadata:
                sources.add(doc.metadata['source'])
        return sorted(list(sources))