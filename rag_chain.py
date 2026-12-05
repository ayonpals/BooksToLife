"""RAG chain module for question answering with Groq."""
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from config import Config


class RAGChain:
    """RAG chain for answering questions using retrieved documents."""
    
    def __init__(self):
        self.llm = ChatGroq(
            groq_api_key=Config.GROQ_API_KEY,
            model_name=Config.GROQ_MODEL,
            temperature=0.1,
            max_tokens=4096
        )
        self.chain = self._create_chain()
    
    def _create_chain(self):
        """Create the RAG chain with prompt template."""
        
        # System prompt for RAG
        system_prompt = """You are a helpful AI assistant that answers questions based ONLY on the provided context documents. 

Rules:
1. Answer ONLY using information from the provided context
2. If the context doesn't contain enough information, say "I don't have enough information in the provided documents to answer this question."
3. Always cite your sources by referencing the document names in your response
4. Be concise but comprehensive
5. If multiple documents contain relevant information, synthesize them

Context documents:
{context}"""

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{question}")
        ])
        
        chain = (
            {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        return chain
    
    def format_context(self, documents: List[Document]) -> str:
        """Format retrieved documents into context string with source citations."""
        if not documents:
            return "No relevant documents found."
        
        context_parts = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get('source', 'Unknown source')
            content = doc.page_content.strip()
            context_parts.append(f"[Document {i}: {source}]\n{content}")
        
        return "\n\n---\n\n".join(context_parts)
    
    def answer(self, question: str, documents: List[Document]) -> Dict[str, Any]:
        """Answer a question using retrieved documents."""
        context = self.format_context(documents)
        
        # Get answer from LLM
        answer = self.chain.invoke({"context": context, "question": question})
        
        # Extract sources
        sources = []
        for doc in documents:
            source = doc.metadata.get('source', 'Unknown')
            if source not in sources:
                sources.append(source)
        
        return {
            "answer": answer,
            "sources": sources,
            "context_used": len(documents)
        }
    
    def stream_answer(self, question: str, documents: List[Document]):
        """Stream answer for real-time display."""
        context = self.format_context(documents)
        
        for chunk in self.chain.stream({"context": context, "question": question}):
            yield chunk