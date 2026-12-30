from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from pypdf import PdfReader
from io import BytesIO

from rag_pipeline import RAGPipeline
from llm import LLMGenerator

from config import API_TITLE, API_VERSION


app = FastAPI(
    title=API_TITLE,
    version=API_VERSION
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

rag = RAGPipeline()


class DocumentRequest(BaseModel):
    text: str = Field(min_length=1)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)


@app.get("/")
def home():
    return {
        "message": "AI-Powered RAG Chatbot API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "documents_indexed": len(rag.vector_store.documents)
    }


@app.post("/ingest")
def ingest_document(request: DocumentRequest):
    try:
        count = rag.ingest_text(request.text)

        if count == 0:
            raise HTTPException(
                status_code=400,
                detail="No readable text found"
            )

        return {
            "message": "Document ingested successfully",
            "chunks_created": count
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        filename = (file.filename or "").lower()
        content = await file.read()

        if filename.endswith(".txt"):
            text = content.decode("utf-8-sig")

        elif filename.endswith(".pdf"):
            reader = PdfReader(BytesIO(content))

            text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

        else:
            raise HTTPException(
                status_code=400,
                detail="Only TXT and PDF files are supported"
            )

        count = rag.ingest_text(text)

        if count == 0:
            raise HTTPException(
                status_code=400,
                detail="No extractable text found in the document"
            )

        return {
            "message": "Document uploaded and indexed successfully",
            "filename": file.filename,
            "chunks_created": count
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        await file.close()


@app.post("/chat")
def chat(request: ChatRequest):
    try:
        context_chunks = rag.retrieve(request.question)

        if not context_chunks:
            return {
                "question": request.question,
                "answer": (
                    "I couldn't find relevant information in the "
                    "uploaded documents to answer your question. "
                    "Please try asking something related to the document."
                ),
                "sources": []
            }

        context = "\n\n".join(context_chunks)

        llm = LLMGenerator()

        answer = llm.generate_answer(
            request.question,
            context
        )

        return {
            "question": request.question,
            "answer": answer,
            "sources": context_chunks
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



