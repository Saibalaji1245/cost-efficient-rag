# Cost-Efficient RAG Application

## Project Overview

This project implements a **Cost-Efficient Retrieval-Augmented Generation (RAG)** application designed for question-answering over diverse document collections (PDF, HTML, Markdown). The core objective is to minimize operational costs by utilizing embedded or self-hosted vector stores while maintaining robust data pipelines, grounded QA with explicit citations, and comprehensive evaluation metrics.

## Key Capabilities

1.  **Cost Minimization**: Achieved by using LanceDB, an embedded vector store, to avoid high-cost managed cloud solutions.
2.  **Robust Data Pipeline**: Supports ingestion of PDF, HTML, and Markdown files with configurable chunking and idempotent re-ingestion using SHA-256 hashing.
3.  **Grounded QA & Source Citation**: Provides accurate answers using top-$k$ retrieved chunks with explicit citations and fallback logic for queries with insufficient context.
4.  **Comprehensive Evaluation**: Includes metrics for retrieval (Recall@k, Hit Rate, MRR, nDCG@k) and answer quality (Faithfulness, Answer Relevance using LLM-as-a-Judge).
5.  **Cost & Latency Analysis**: Models monthly costs at various vector scales and tracks query latency.

## Architecture Diagram

```mermaid
graph TD
    A[User Query] --> B(FastAPI API)
    B --> C{RAG Pipeline}
    C --> D[Vector Store (LanceDB)]
    C --> E[LLM (OpenAI GPT-4o)]
    F[Document Upload] --> G{Ingestion Pipeline}
    G --> H[Raw Documents (data/raw_documents)]
    G --> D
    D -- Embeddings --> I[Sentence Transformers]
    C -- Metrics --> J[Logger]
    K[Evaluation Script] --> C
    K --> D
    K --> L[Evaluation Dataset (data/eval_dataset.json)]
    L --> K
    K --> M[Results (results/)]
```

## Technical Requirements

*   **Operating System**: Linux, macOS, or Windows (WSL2 recommended).
*   **Python Version**: Python 3.10 or higher.
*   **Hardware**: At least 8 GB RAM (16 GB recommended).

## Technology Stack

| Layer | Component / Library | Purpose |
|---|---|---|
| **Web Framework & Interface** | `FastAPI` | High-performance RESTful API endpoints, async handlers, auto-generated OpenAPI documentation. |
| **Document Ingestion & Text Processing** | `pypdf`, `beautifulsoup4`, `markdown` | Extract text from PDF, HTML, and Markdown files. |
| **Vector Store & Embeddings** | `lancedb`, `sentence-transformers` | Embedded vector database for persistence and efficient similarity search; converts text to vector embeddings. |
| **LLM Integration** | `openai` | Interface with OpenAI models for answer generation and evaluation. |
| **Evaluation & Metrics** | `ragas`, `pandas`, `numpy` | Framework for RAG evaluation metrics (retrieval and answer quality). |
| **Utilities & Config** | `python-dotenv`, `loguru` | Environment variable management and structured logging. |

## Project Structure

```
cost-efficient-rag/
├── data/
│   ├── raw_documents/          # Ingested PDF, HTML, MD files
│   └── eval_dataset.json       # Fixed 15-30 question set with gold context/answers
├── src/
│   ├── __init__.py
│   ├── config.py               # Environment variable loading & app configuration
│   ├── ingestion.py            # Loading, chunking, hashing, and idempotent re-ingestion
│   ├── vector_store.py         # Embedding initialization & Vector DB interface
│   ├── rag_pipeline.py         # Top-k retrieval, prompt building, LLM generation
│   ├── logger.py               # Latency, token usage, and query logging setup
│   └── api.py                  # FastAPI endpoints or CLI interface
├── eval/
│   ├── evaluate_retrieval.py   # Code to compute Recall@k, MRR, nDCG@k
│   ├── evaluate_answer.py      # LLM-as-a-judge evaluation (faithfulness, relevance)
│   └── cost_analysis.py        # Cost estimation logic & theoretical scaling model
├── results/
│   ├── eval_results.json       # Raw evaluation metrics output
│   └── cost_benchmark_table.md # Summary table for 100K / 1M / 10M scales
├── .env.example                # Template for environment variables
├── requirements.txt            # Python dependencies
└── README.md                   # Setup instructions, architecture diagram & discussion
```

## Step-by-Step Guide to Run the Application

Follow these steps to set up and run the Cost-Efficient RAG Application:

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/cost-efficient-rag.git
cd cost-efficient-rag
```

### 2. Set up Python Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the root directory of the project, based on the `.env.example` file. Replace `your_openai_api_key_here` with your actual OpenAI API key.

```ini
OPENAI_API_KEY="your_openai_api_key_here"
VECTOR_STORE_PATH=./data/lancedb_store
EMBEDDING_MODEL_NAME=all-MiniLM-L6-v2
DEFAULT_CHUNK_SIZE=500
DEFAULT_CHUNK_OVERLAP=50
```

### 5. Run the FastAPI Application

Start the FastAPI server. The `--reload` flag is useful for development as it automatically reloads the server on code changes.

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

### 6. Access API Documentation

Once the application is running, you can access the interactive API documentation (Swagger UI) in your web browser at:

`http://localhost:8000/docs`

Here you can explore all available endpoints, their request/response schemas, and test them directly.

### 7. Run Evaluation (Optional)

To run the evaluation scripts and generate metrics:

```bash
# First, ingest some documents (e.g., place PDFs in data/raw_documents and use the /ingest endpoint)
# Then, run retrieval evaluation
python3 eval/evaluate_retrieval.py
# And answer quality evaluation (requires OpenAI API key)
python3 eval/evaluate_answer.py
```

### 8. View Cost Benchmark

The `cost_benchmark_table.md` file in the `results/` directory contains the cost analysis:

```bash
cat results/cost_benchmark_table.md
```

## References

[1] FastAPI Documentation: [https://fastapi.tiangolo.com/](https://fastapi.tiangolo.com/)
[2] LanceDB Documentation: [https://lancedb.com/](https://lancedb.com/)
[3] Ragas Documentation: [https://docs.ragas.io/](https://docs.ragas.io/)
[4] Sentence Transformers: [https://www.sbert.net/](https://www.sbert.net/)
[5] OpenAI API Documentation: [https://platform.openai.com/docs/](https://platform.openai.com/docs/)
[6] PyPDF Documentation: [https://pypdf.readthedocs.io/en/stable/](https://pypdf.readthedocs.io/en/stable/)
[7] BeautifulSoup Documentation: [https://www.crummy.com/software/BeautifulSoup/bs4/doc/](https://www.crummy.com/software/BeautifulSoup/bs4/doc/)
[8] Python Markdown: [https://python-markdown.github.io/](https://python-markdown.github.io/)
