from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .rag_engine import engine

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Nimbus RAG Chatbot", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PasteBody(BaseModel):
    title: str
    text: str


class ChatBody(BaseModel):
    message: str


def _extract_pdf_text(raw: bytes) -> str:
    from io import BytesIO
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(raw))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/documents")
def list_documents():
    docs = engine.list_documents()
    return [
        {"id": d.id, "title": d.title, "chars": d.char_count, "chunks": d.chunk_count}
        for d in docs
    ]


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    raw = await file.read()
    filename = file.filename or "document"

    if filename.lower().endswith(".pdf"):
        text = _extract_pdf_text(raw)
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1", errors="ignore")

    if not text.strip():
        raise HTTPException(400, "Couldn't extract any text from that file.")

    try:
        doc = engine.add_document(title=filename, text=text)
    except ValueError as e:
        raise HTTPException(400, str(e))

    return {"id": doc.id, "title": doc.title, "chars": doc.char_count, "chunks": doc.chunk_count}


@app.post("/api/paste")
def paste_document(body: PasteBody):
    if not body.text.strip():
        raise HTTPException(400, "Pasted text is empty.")
    title = body.title.strip() or "Pasted note"
    try:
        doc = engine.add_document(title=title, text=body.text)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"id": doc.id, "title": doc.title, "chars": doc.char_count, "chunks": doc.chunk_count}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    ok = engine.remove_document(doc_id)
    if not ok:
        raise HTTPException(404, "Document not found.")
    return {"deleted": doc_id}


@app.delete("/api/documents")
def clear_documents():
    engine.clear()
    return {"cleared": True}


@app.post("/api/chat")
def chat(body: ChatBody):
    if not body.message.strip():
        raise HTTPException(400, "Message is empty.")
    result = engine.answer(body.message.strip())
    return result


# ---- static frontend ----
app.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")
