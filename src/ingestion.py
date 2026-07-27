import hashlib
import os
from typing import List, Dict, Any
from pypdf import PdfReader
from bs4 import BeautifulSoup
import markdown
from langchain.text_splitter import RecursiveCharacterTextSplitter
from .config import settings

class DocumentIngestor:
    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        self.chunk_size = chunk_size or settings.DEFAULT_CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.DEFAULT_CHUNK_OVERLAP
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
        )

    def load_pdf(self, file_path: str) -> str:
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text

    def load_html(self, file_path: str) -> str:
        with open(file_path, 'r', encoding='utf-8') as f:
            soup = BeautifulSoup(f, 'html.parser')
            return soup.get_text()

    def load_markdown(self, file_path: str) -> str:
        with open(file_path, 'r', encoding='utf-8') as f:
            md_text = f.read()
            html = markdown.markdown(md_text)
            soup = BeautifulSoup(html, 'html.parser')
            return soup.get_text()

    def generate_chunk_id(self, source_path: str, chunk_index: int, text: str) -> str:
        """Generate a deterministic unique ID for a text chunk."""
        raw_identifier = f"{source_path}_{chunk_index}_{text}"
        return hashlib.sha256(raw_identifier.encode('utf-8')).hexdigest()

    def process_file(self, file_path: str) -> List[Dict[str, Any]]:
        ext = os.path.splitext(file_path)[1].lower()
        if ext == '.pdf':
            text = self.load_pdf(file_path)
        elif ext in ['.html', '.htm']:
            text = self.load_html(file_path)
        elif ext in ['.md', '.markdown']:
            text = self.load_markdown(file_path)
        else:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()

        chunks = self.text_splitter.split_text(text)
        processed_chunks = []
        for i, chunk_text in enumerate(chunks):
            chunk_id = self.generate_chunk_id(file_path, i, chunk_text)
            processed_chunks.append({
                "id": chunk_id,
                "text": chunk_text,
                "source": file_path,
                "chunk_index": i,
                "file_type": ext.strip('.')
            })
        return processed_chunks
