from typing import List, Dict, Any, Optional
import os
from openai import OpenAI
from .config import settings
from .vector_store import VectorStoreManager

class RAGPipeline:
    def __init__(self, vector_store: VectorStoreManager):
        self.vector_store = vector_store
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self.fallback_message = "I do not have sufficient information in the provided context to answer this question."
        self.threshold = 0.5 # Cosine similarity threshold

    def build_prompt(self, query: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
        formatted_contexts = []
        for chunk in retrieved_chunks:
            formatted_contexts.append(
                f"[Doc: {os.path.basename(chunk['source'])}, Chunk: {chunk['id']}]\n{chunk['text']}"
            )
        
        context_block = "\n\n".join(formatted_contexts)
        
        return f"""You are a precise QA assistant. Answer the user question using ONLY the context provided below.
For every factual claim, cite the source using the chunk ID in brackets [Doc: <source>, Chunk: <id>].
If the provided context does not contain enough information to answer the question, output exact text:
"{self.fallback_message}"

Context:
{context_block}

Question: {query}
Answer:"""

    def query(self, query: str, top_k: int = 3, file_type_filter: str = None) -> Dict[str, Any]:
        # 1. Retrieval
        results = self.vector_store.search(query, top_k=top_k, file_type_filter=file_type_filter)
        
        # LanceDB search results include '_distance'. For cosine, 1 - distance is similarity.
        # If distance > threshold, it's not relevant enough.
        if not results or results[0].get("_distance", 1.0) > (1 - self.threshold):
            return {
                "answer": self.fallback_message,
                "sources": [],
                "retrieved_chunks": []
            }

        # 2. Prompt Building
        prompt = self.build_prompt(query, results)
        
        # 3. Generation
        response = self.client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        
        answer = response.choices[0].message.content
        
        return {
            "answer": answer,
            "sources": [os.path.basename(r["source"]) for r in results],
            "retrieved_chunks": results
        }
