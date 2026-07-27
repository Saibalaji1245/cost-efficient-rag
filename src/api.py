from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import time
import os
import shutil
from .config import settings
from .ingestion import DocumentIngestor
from .vector_store import VectorStoreManager
from .rag_pipeline import RAGPipeline
from loguru import logger

app = FastAPI(title=settings.PROJECT_NAME)

ingestor = DocumentIngestor()
vector_store = VectorStoreManager()
rag_pipeline = RAGPipeline(vector_store)

class QueryRequest(BaseModel):
    query: str
    top_k: int = 3
    file_type_filter: Optional[str] = None

class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    latency_ms: float
    estimated_cost_usd: float

@app.post("/ingest")
async def ingest_file(file: UploadFile = File(...)):
    temp_path = f"data/raw_documents/{file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    try:
        chunks = ingestor.process_file(temp_path)
        vector_store.upsert_chunks(chunks)
        return {"message": f"Successfully ingested {len(chunks)} chunks from {file.filename}", "chunks_count": len(chunks)}
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query", response_model=QueryResponse)
async def query_rag(request: QueryRequest):
    start_time = time.time()
    
    try:
        result = rag_pipeline.query(
            request.query, 
            top_k=request.top_k, 
            file_type_filter=request.file_type_filter
        )
        
        latency = (time.time() - start_time) * 1000
        
        # Simple cost estimation for GPT-4o (approximate)
        # Input: $5/1M tokens, Output: $15/1M tokens
        # Assuming average 500 tokens input, 200 tokens output
        estimated_cost = (500 * 5 / 1_000_000) + (200 * 15 / 1_000_000)
        
        logger.info(f"Query: {request.query} | Latency: {latency:.2f}ms | Cost: ${estimated_cost:.6f}")
        
        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "latency_ms": latency,
            "estimated_cost_usd": estimated_cost
        }
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
