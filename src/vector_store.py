import lancedb
import pandas as pd
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
from .config import settings

class VectorStoreManager:
    def __init__(self, db_path: str = None, table_name: str = "rag_chunks"):
        self.db_path = db_path or settings.VECTOR_STORE_PATH
        self.db = lancedb.connect(self.db_path)
        self.table_name = table_name
        self.model = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)

    def _get_table(self):
        if self.table_name in self.db.table_names():
            return self.db.open_table(self.table_name)
        return None

    def upsert_chunks(self, chunks: List[Dict[str, Any]]):
        if not chunks:
            return

        # Generate embeddings
        texts = [c["text"] for c in chunks]
        embeddings = self.model.encode(texts).tolist()

        data = []
        for i, chunk in enumerate(chunks):
            data.append({
                "id": chunk["id"],
                "vector": embeddings[i],
                "text": chunk["text"],
                "source": chunk["source"],
                "chunk_index": chunk["chunk_index"],
                "file_type": chunk["file_type"]
            })

        df = pd.DataFrame(data)
        table = self._get_table()
        if table:
            # Idempotent re-ingestion: filter out existing IDs
            existing_ids = set(table.to_pandas()["id"].tolist())
            new_df = df[~df["id"].isin(existing_ids)]
            if not new_df.empty:
                table.add(new_df)
        else:
            self.db.create_table(self.table_name, data=df)

    def search(self, query: str, top_k: int = 5, file_type_filter: str = None):
        table = self._get_table()
        if not table:
            return []

        query_vector = self.model.encode(query).tolist()
        search_query = table.search(query_vector).limit(top_k)

        if file_type_filter:
            search_query = search_query.where(f"file_type = '{file_type_filter}'")

        results = search_query.to_pandas()
        return results.to_dict(orient="records")
