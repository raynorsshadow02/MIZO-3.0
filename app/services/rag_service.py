import math
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from app.db.database import add_knowledge_doc, add_knowledge_chunk, get_all_chunks, get_all_knowledge_docs, delete_knowledge_doc


class RAGService:
    """Document processing and semantic retrieval for Mizo knowledge grounding."""

    _cached_db_path: Optional[str] = None
    _cached_chunks: Optional[List[Dict[str, Any]]] = None
    _cached_tokenized_chunks: Optional[List[Tuple[Dict[str, Any], List[str]]]] = None
    _query_cache: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}

    @classmethod
    def invalidate_cache(cls):
        """Clears in-memory chunk and query caches when documents are modified."""
        cls._cached_chunks = None
        cls._cached_tokenized_chunks = None
        cls._query_cache.clear()
        cls._cached_db_path = None

    @staticmethod
    def extract_text_from_pdf(pdf_path: Path) -> str:
        """Extract plain text from PDF using pypdf."""
        try:
            import pypdf
            reader = pypdf.PdfReader(str(pdf_path))
            text_parts = []
            for page in reader.pages:
                t = page.extract_text()
                if t:
                    text_parts.append(t)
            return "\n".join(text_parts)
        except Exception as e:
            print(f"[RAG] PDF extraction failed: {e}")
            return ""

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 400, overlap: int = 50) -> List[str]:
        """Split text into overlapping clean chunks."""
        text = re.sub(r'\s+', ' ', text).strip()
        if not text:
            return []
        words = text.split()
        step = max(1, chunk_size - min(overlap, chunk_size - 1)) if chunk_size > 1 else 1
        chunks = []
        i = 0
        while i < len(words):
            chunk_words = words[i:i + max(1, chunk_size)]
            chunks.append(" ".join(chunk_words))
            i += step
            if i >= len(words):
                break
        return chunks

    @classmethod
    def index_document(cls, file_path: Path, original_filename: str) -> int:
        """Parse, chunk, and index a document into SQLite."""
        cls.invalidate_cache()
        if file_path.suffix.lower() == ".pdf":
            content = cls.extract_text_from_pdf(file_path)
        else:
            try:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except Exception:
                content = ""

        title = original_filename.replace("_", " ").rsplit(".", 1)[0]
        if not content.strip():
            doc_id = add_knowledge_doc(
                filename=original_filename,
                file_path=str(file_path),
                title=title,
                chunks_count=0
            )
            cls.invalidate_cache()
            return doc_id

        chunks = cls.chunk_text(content)
        doc_id = add_knowledge_doc(
            filename=original_filename,
            file_path=str(file_path),
            title=title,
            chunks_count=len(chunks)
        )

        for idx, chunk_text in enumerate(chunks):
            add_knowledge_chunk(doc_id=doc_id, chunk_index=idx, content=chunk_text)

        cls.invalidate_cache()
        return doc_id

    @classmethod
    def _get_tokenized_chunks(cls) -> List[Tuple[Dict[str, Any], List[str]]]:
        from app.config import settings
        curr_db = str(settings.DATABASE_PATH)
        if cls._cached_tokenized_chunks is not None and cls._cached_db_path == curr_db:
            return cls._cached_tokenized_chunks

        if cls._cached_db_path != curr_db:
            cls._query_cache.clear()

        chunks = get_all_chunks()
        tokenized = []
        for ch in chunks:
            c_words = re.findall(r'\w+', ch["content"].lower())
            tokenized.append((ch, c_words))

        cls._cached_chunks = chunks
        cls._cached_tokenized_chunks = tokenized
        cls._cached_db_path = curr_db
        return tokenized

    @classmethod
    def query_knowledge(cls, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Retrieve top relevant chunks matching the user query using keyword/BM25-style scoring."""
        import time as _time
        from app.config import settings
        clean_q = query.strip().lower()
        curr_db = str(settings.DATABASE_PATH)
        cache_key = f"{curr_db}__{clean_q}__k{top_k}"

        # Check query cache with DB path scope and 60s TTL
        if cache_key in cls._query_cache:
            cached_ts, cached_res = cls._query_cache[cache_key]
            if (_time.time() - cached_ts) < 60.0:
                return cached_res
            cls._query_cache.pop(cache_key, None)

        tokenized_chunks = cls._get_tokenized_chunks()
        if not tokenized_chunks:
            return []

        query_terms = set(re.findall(r'\w+', clean_q))
        if not query_terms:
            return []

        scored_chunks = []
        for ch, chunk_words in tokenized_chunks:
            if not chunk_words:
                continue

            # Calculate match score
            score = 0
            for term in query_terms:
                count = chunk_words.count(term)
                if count > 0:
                    score += (1 + math.log(count)) * (1.0 / (1.0 + math.log(len(chunk_words))))

            if score > 0:
                scored_chunks.append({
                    "id": ch["id"],
                    "doc_id": ch["doc_id"],
                    "content": ch["content"],
                    "score": round(score, 4)
                })

        scored_chunks.sort(key=lambda x: x["score"], reverse=True)
        result = scored_chunks[:top_k]

        # Cache result (keep cache size bounded to 100 entries)
        if len(cls._query_cache) > 100:
            cls._query_cache.clear()
        import time
        cls._query_cache[cache_key] = (time.time(), result)

        return result


rag_service = RAGService()
