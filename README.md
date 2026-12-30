# AI-Powered RAG Chatbot

An AI-powered Retrieval-Augmented Generation (RAG) chatbot that allows users to upload documents and ask questions based on their content. The application combines semantic search with Large Language Model (LLM) generation to produce context-aware answers grounded in retrieved document content.

## Features

- Upload TXT and PDF documents.
- Extract and process document text.
- Split documents into smaller chunks.
- Generate semantic embeddings using Sentence Transformers.
- Store and retrieve document embeddings using FAISS.
- Generate context-aware responses using the Gemini API.
- Display relevant source chunks alongside chatbot responses.
- Handle questions that are outside the uploaded document context.
- Interactive web-based chatbot interface.
- REST API endpoints built using FastAPI.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Embedding Model | Sentence Transformers |
| Vector Database | FAISS |
| Large Language Model | Google Gemini API |
| PDF Processing | PyPDF |
| Testing | Pytest |

## Architecture

The application follows a Retrieval-Augmented Generation workflow:

1. **Document Upload:** Users upload TXT or PDF documents.
2. **Text Extraction:** Extracts readable text from uploaded documents.
3. **Text Chunking:** Divides extracted content into smaller chunks.
4. **Embedding Generation:** Converts chunks into numerical vector representations using Sentence Transformers.
5. **Vector Storage:** Stores embeddings in a FAISS index.
6. **Query Processing:** Converts user questions into embeddings.
7. **Semantic Retrieval:** Retrieves relevant document chunks using vector similarity search.
8. **Answer Generation:** Sends the retrieved context and user question to the Gemini API.
9. **Response Display:** Displays the generated answer and relevant source chunks in the frontend.

## Project Structure

```text
AI-POWERED-RAG-CHATBOT/
│
├── backend/
│   ├── app.py
│   ├── config.py
│   ├── embeddings.py
│   ├── llm.py
│   ├── rag_pipeline.py
│   ├── vectorstore.py
│   ├── requirements.txt
│   └── tests/
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/k-keerthipriya/AI-POWERED-RAG-CHATBOT.git
```

### 2. Navigate to the Backend

```bash
cd AI-POWERED-RAG-CHATBOT/backend
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the Gemini API Key

Set your Gemini API key as an environment variable.

Windows PowerShell:

```powershell
$env:GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
```

Never commit API keys or other secrets to GitHub.

### 6. Start the Backend Server

```bash
python -m uvicorn app:app --reload
```

Backend URL:

```text
http://127.0.0.1:8000
```

API Documentation:

```text
http://127.0.0.1:8000/docs
```

### 7. Run the Frontend

Open `frontend/index.html` in your web browser.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Check API status |
| GET | `/health` | Check application health |
| POST | `/ingest` | Ingest text content |
| POST | `/upload` | Upload TXT or PDF documents |
| POST | `/chat` | Ask questions about uploaded documents |

## Testing

Run the automated test suite from the backend directory:

```bash
python -m pytest -v
```

The project includes tests for text chunking and vector store operations.

## Example Use Case

Upload a document about solar energy and ask:

**Question:** What is the main job of an inverter in a solar panel system?

**Expected response:** The chatbot retrieves relevant information from the uploaded document and generates an answer explaining that an inverter converts DC electricity into AC electricity.

If a question cannot be answered using the uploaded document, the chatbot indicates that no relevant information was found instead of generating an unsupported answer.

## Future Improvements

- Support for additional document formats.
- Improved retrieval and ranking strategies.
- Conversation history and multi-turn interactions.
- Streaming LLM responses.
- Advanced document processing and metadata filtering.
- Deployment using cloud infrastructure.

## Author

**Keerthi Priya Konduru**


