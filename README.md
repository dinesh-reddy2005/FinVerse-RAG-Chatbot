# Finverse — AI-Powered Financial Knowledge Assistant

An intelligent financial knowledge assistant built with **Retrieval-Augmented Generation (RAG)**, LangChain, Groq, Hugging Face embeddings, and Supabase Vector Storage. Finverse retrieves relevant information from a financial knowledge base and generates context-grounded responses through an API.

---

## Overview

Finverse is an AI-powered financial assistant designed to make financial knowledge easier to access through natural-language conversations.

Instead of relying entirely on an LLM's pretrained knowledge, Finverse retrieves relevant information from its knowledge base and uses that context to generate answers. This approach helps improve answer relevance, reduce unsupported responses, and provide answers grounded in available documents.

The project implements a document-based RAG pipeline with vector embeddings, semantic retrieval, LLM-powered response generation, conversation history, and an API layer.

> **Current knowledge scope:** The RAG chatbot works with its configured financial knowledge documents. It does not independently retrieve live banking balances, real-time transactions, or live financial account information.

---

## Key Features

- **Retrieval-Augmented Generation (RAG):** Generates responses using retrieved knowledge instead of relying solely on pretrained LLM knowledge.
- **PDF Knowledge Ingestion:** Loads and processes financial knowledge documents.
- **Document Chunking:** Splits documents into manageable chunks for efficient retrieval.
- **Semantic Embeddings:** Converts document chunks and user queries into vector representations.
- **Supabase Vector Storage:** Stores and retrieves document embeddings using Supabase.
- **Context-Aware Retrieval:** Retrieves relevant document chunks based on user questions.
- **LLM-Powered Responses:** Uses Groq inference to generate natural-language answers.
- **Intent Routing:** Distinguishes between document-related questions, conversation-history questions, and general queries.
- **Conversation History:** Supports session-based conversational context.
- **Grounded Answering:** Uses retrieved context to answer knowledge-base questions and provides a fallback when sufficient evidence is unavailable.
- **FastAPI Backend:** Exposes the chatbot functionality through REST API endpoints.

---


### Architecture Workflow

#### 1. Knowledge Ingestion

The source PDF is loaded and its text is extracted.

#### 2. Document Chunking

The extracted text is divided into smaller overlapping chunks to preserve contextual continuity and improve retrieval.

#### 3. Embedding Generation

Hugging Face embedding models convert document chunks into numerical vector representations.

#### 4. Vector Storage

The generated embeddings and document metadata are stored in Supabase for semantic search.

#### 5. User Query Processing

The user submits a question through the API. The application processes the query and routes it to the appropriate chain.

#### 6. Context Retrieval

The query is converted into an embedding and used to retrieve semantically relevant document chunks from Supabase.

#### 7. Response Generation

The retrieved context and user question are passed to the configured Groq LLM through a prompt.

#### 8. Grounded Answer

The model generates a response using the retrieved information, with a fallback when the available context is insufficient.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | RAG orchestration and chains |
| Groq | Large Language Model inference |
| Hugging Face | Embedding model integration |
| Sentence Transformers | Semantic embedding generation |
| Supabase | Vector storage and similarity retrieval |
| FastAPI | REST API backend |
| Uvicorn | ASGI server |
| PyPDF | PDF document processing |
| Python dotenv | Environment variable management |

---


### File Descriptions

| File | Description |
|---|---|
| `ingest.py` | Loads, splits, embeds, and stores knowledge documents |
| `api.py` | Exposes chatbot functionality through FastAPI endpoints |
| `main.py` | Application entry point for chatbot execution |
| `src/config.py` | Configuration, environment variables, and model settings |
| `src/prompts.py` | Prompt templates and instructions for LLM responses |
| `src/chains.py` | LangChain chains and query-processing logic |
| `src/rag_pipeline.py` | Retrieval and response-generation pipeline |
| `data/` | Knowledge-base documents |
| `requirements.txt` | Python dependencies |
| `.env` | Local environment configuration and credentials |

---

## RAG Pipeline Configuration

The current pipeline uses the following core components:

| Component | Configuration |
|---|---|
| Knowledge source | Financial knowledge PDF |
| Chunking strategy | Recursive character text splitting |
| Chunk size | 1000 characters |
| Chunk overlap | 200 characters |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector database | Supabase |
| Retrieval | Similarity-based retrieval |
| Retrieved documents | Top 3 chunks (`k = 3`) |
| LLM provider | Groq |
| LLM model | `openai/gpt-oss-20b` |
| Conversation history | Session-based in-memory history |
| History window | Last 10 messages |

*Model and retrieval settings are configurable in the project configuration and may be changed as the project evolves.*

---

## Query Routing

Finverse supports different query-processing paths to handle user questions appropriately.

| Query Type | Purpose |
|---|---|
| `DOCUMENT` | Questions requiring information from the knowledge base |
| `HISTORY` | Questions referring to previous conversation messages |
| `GENERAL` | General conversational questions |

This routing approach helps the application distinguish between document-grounded questions and other conversational requests.

---

## API Endpoints

The FastAPI backend exposes the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Root endpoint to verify API availability |
| `POST` | `/chat` | Submit a message and receive a chatbot response |
| `DELETE` | `/clear-history/{session_id}` | Clear conversation history for a session |

### API Documentation

FastAPI automatically generates interactive API documentation.

Once the server is running, access:

- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`

---

## Getting Started

### Prerequisites

Ensure the following are installed:

- Python 3.10+
- Git
- Supabase account and project
- Groq API key

---

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Finverse-RAG-Chatbot.git
```

### 2. Navigate to the Project Directory

```bash
cd Finverse-RAG-Chatbot
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```cmd
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file in the project root directory.

Configure the required API credentials and Supabase settings.

```env
GROQ_API_KEY=your_groq_api_key

SUPABASE_URL=your_supabase_project_url
SUPABASE_KEY=your_supabase_api_key

SUPABASE_TABLE_NAME=your_vector_table_name
SUPABASE_QUERY_NAME=your_vector_search_function
```

Replace the placeholder values with your actual configuration.

> **Security:** Never commit your `.env` file, API keys, passwords, or private credentials to GitHub.

---

## Supabase Configuration

Finverse uses Supabase as its vector database.

The Supabase project must be configured with:

- A vector-enabled database
- A table for document embeddings
- A vector similarity search function
- Appropriate database permissions

The table and query function names are configured through environment variables.

Ensure the Supabase schema and search function are compatible with the vector-store integration used in the project.

---

## Running the Application

### Step 1 — Ingest Knowledge Documents

Run the ingestion pipeline:

```bash
python ingest.py
```

This process:

1. Loads the financial knowledge PDF.
2. Extracts the document text.
3. Splits the text into chunks.
4. Generates embeddings.
5. Stores the document vectors in Supabase.

Successful ingestion should confirm that the document embeddings have been stored.

### Step 2 — Start the FastAPI Server

```bash
uvicorn api:app --reload
```

The server should start at:

```text
http://127.0.0.1:8000
```

### Step 3 — Open API Documentation

Navigate to:

```text
http://127.0.0.1:8000/docs
```

Use the Swagger interface to test the available endpoints.

---

## Example Usage

### Example Knowledge-Based Questions

Users can ask questions related to information available in the configured knowledge base.

Examples:

- What services does Finverse provide?
- Explain the financial concepts covered in the knowledge base.
- What information is available about the Finverse system?
- Summarize the relevant information about a topic in the knowledge documents.
- Explain a concept based on the uploaded financial document.

The chatbot should use relevant retrieved context when answering document-based questions.

### Questions Outside the Knowledge Base

When information is not available in the retrieved context, the assistant should avoid inventing facts and use an appropriate fallback response.

Example:

> I don't have sufficient information in the available Finverse data to answer this question.

---

## Security and Responsible AI

Finverse is designed with the following principles:

- **Grounded responses:** Knowledge-based answers should rely on retrieved context.
- **No fabricated financial information:** Financial values and facts should not be invented.
- **Credential protection:** API keys are managed through environment variables.
- **Data access boundaries:** Sensitive or unauthorized information should not be exposed.
- **Controlled knowledge scope:** Responses should respect the information available to the application.
- **Transparency:** The system should indicate when sufficient information is unavailable.

The current RAG knowledge base contains shared financial documentation and is not a live banking-data retrieval system.

---

## Limitations

- Responses depend on the quality and completeness of the knowledge documents.
- Retrieval accuracy depends on chunking, embeddings, and similarity-search configuration.
- The chatbot cannot retrieve real-time financial information unless an appropriate live data integration is implemented.
- Conversation history is maintained in memory and is not persistent across application restarts.
- The current knowledge ingestion process is document-based.
- LLM responses may still require validation for important financial decisions.

---

## Future Improvements

- Add support for multiple knowledge documents.
- Improve retrieval using reranking and hybrid search.
- Evaluate retrieval quality and response accuracy.
- Implement persistent conversation history.
- Enhance role-based knowledge authorization.
- Integrate structured financial data retrieval.
- Add comprehensive logging and monitoring.
- Implement automated testing.
- Build a dedicated chatbot frontend.
- Deploy the API to a cloud environment.
- Improve security, scalability, and production readiness.

---

## Development Status

Finverse is an actively developed project.

The current implementation focuses on building a document-grounded financial chatbot using a RAG architecture, vector embeddings, Supabase storage, LangChain orchestration, Groq inference, and a FastAPI backend.

Future development will focus on retrieval quality, additional data integrations, improved access control, evaluation, and deployment.

---

## Author

**Dinesh Reddy**

AI / Machine Learning | Python | Generative AI | RAG | LangChain

---


---

<p align="center">
  <strong>Finverse — Bringing financial knowledge closer through AI.</strong>
</p>
