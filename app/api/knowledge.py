from pathlib import Path
import asyncio
from fastapi import APIRouter, Depends, UploadFile, File, HTTPException, Query
from app.config import settings
from app.db.database import get_all_knowledge_docs, delete_knowledge_doc
from app.services.rag_service import rag_service
from app.services.security import verify_admin_access, safe_upload_path

MAX_KNOWLEDGE_UPLOAD_BYTES = 20 * 1024 * 1024

router = APIRouter(
    prefix="/api/v1/knowledge",
    tags=["Knowledge Base & RAG"],
    dependencies=[Depends(verify_admin_access)],
)


@router.get("/documents")
async def list_documents():
    """List all indexed knowledge documents."""
    return get_all_knowledge_docs()


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF or text document for chunking and RAG indexing."""
    filename = file.filename or "document.pdf"
    saved_path = safe_upload_path(settings.UPLOAD_DIR, filename, fallback="document.pdf")
    content_bytes = await file.read()
    if len(content_bytes) > MAX_KNOWLEDGE_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded document exceeds 20MB limit")

    with open(saved_path, "wb") as f:
        f.write(content_bytes)

    try:
        doc_id = await asyncio.to_thread(rag_service.index_document, saved_path, Path(filename).name)
        return {
            "success": True,
            "message": f"Document '{Path(filename).name}' uploaded and indexed successfully.",
            "doc_id": doc_id
        }
    except Exception:
        if saved_path.exists():
            try:
                saved_path.unlink()
            except Exception:
                pass
        raise HTTPException(status_code=500, detail="Failed to process uploaded document")


@router.get("/search")
async def search_knowledge(q: str = Query(..., description="Search query")):
    """Query knowledge base for semantic chunk matches."""
    chunks = rag_service.query_knowledge(q, top_k=5)
    return {"query": q, "results": chunks}


@router.delete("/documents/{doc_id}")
async def remove_document(doc_id: int):
    """Delete a document, its indexed chunks, and its uploaded file."""
    docs = get_all_knowledge_docs()
    target = next((d for d in docs if d.get("id") == doc_id), None)
    delete_knowledge_doc(doc_id)
    rag_service.invalidate_cache()
    if target and target.get("file_path"):
        try:
            fp = Path(target["file_path"]).resolve()
            if fp.is_relative_to(settings.UPLOAD_DIR.resolve()) and fp.exists():
                fp.unlink()
        except Exception:
            pass
    return {"success": True, "message": f"Document {doc_id} deleted."}
