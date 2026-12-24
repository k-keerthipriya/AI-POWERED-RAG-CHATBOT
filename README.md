# AI-Powered RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot developed using Python and modern AI technologies to retrieve relevant information from documents.

### Technologies Used
- **Python** – Core application development
- **Sentence Transformers** – Text embedding generation
- **FAISS** – Vector storage and similarity search
- **FastAPI** – Backend API development
- **HTML, CSS, JavaScript** – Frontend interface

### Project Overview
The project implements a basic RAG pipeline that processes text documents, splits them into smaller chunks, converts the chunks into numerical embeddings, and stores the vectors using FAISS.

When a user submits a query, the system can retrieve relevant document chunks through vector similarity search. These retrieved results can serve as contextual information for generating relevant, context-aware responses.

### Key Components
1. **Document Chunking:** Splits text into smaller sections for processing.
2. **Text Embeddings:** Converts text into vector representations using Sentence Transformers.
3. **Vector Search:** Uses FAISS to retrieve similar document chunks.
4. **Backend:** Uses FastAPI to expose application functionality.
5. **Frontend:** Provides a simple HTML-based chatbot interface.

### Project Status
Basic RAG components and frontend implementation are in progress. End-to-end integration and testing are pending.
