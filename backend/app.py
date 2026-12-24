from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag_pipeline import RAGPipeline

app = FastAPI(title="AI-Powered RAG Chatbot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

rag = RAGPipeline()


class DocumentRequest(BaseModel):
    text: str


class ChatRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {"message": "RAG Chatbot API is running!"}


@app.post("/ingest")
def ingest_document(request: DocumentRequest):
    try:
        count = rag.ingest_text(request.text)
        return {
            "message": "Document ingested successfully",
            "chunks_created": count
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat")
def chat(request: ChatRequest):
    try:
        results = rag.retrieve(request.question)

        return {
            "question": request.question,
            "answer": "Retrieved context: " + " ".join(results),
            "sources": results
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

