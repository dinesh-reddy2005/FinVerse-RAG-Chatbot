
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel
from typing import Dict, List

from langchain_core.messages import HumanMessage, AIMessage

from src.rag_pipeline import rag_chain


app = FastAPI(
    title="Finverse RAG API",
    description="Finverse Grounded Question Answering",
    version="1.0.0"
)


# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# Chat History
store: Dict[str, List] = {}


# Request Model
class ChatRequest(BaseModel):

    session_id: str
    question: str
    role: str


# Home
@app.get("/")
def home():

    return {
        "message": "Finverse RAG API is running"
    }


# Chat Endpoint
@app.post("/chat")
def chat(request: ChatRequest):

    try:

        session_id = request.session_id
        question = request.question.strip()
        role = request.role.strip().lower()


        # Validate Question
        if not question:

            raise HTTPException(
                status_code=400,
                detail="Question cannot be empty"
            )


        # Session
        session_key = f"{session_id}_{role}"

        if session_key not in store:

            store[session_key] = []

        chat_history = store[session_key]


        # Invoke RAG Chain
        answer = rag_chain.invoke(
            {
                "input": question,
                "chat_history": chat_history[-10:],
                "role": role
            }
        )


        # Store Conversation
        chat_history.append(
            HumanMessage(content=question)
        )

        chat_history.append(
            AIMessage(content=answer)
        )


        # Response
        return {
            "session_id": session_id,
            "role": role,
            "question": question,
            "answer": answer
        }


    except HTTPException:

        raise


    except Exception as e:

        print("Error:", str(e))

        raise HTTPException(
            status_code=500,
            detail="Error processing question"
        )


# Clear Chat History
@app.delete("/clear-history/{session_id}")
def clear_history(session_id: str):

    keys = [
        key for key in store
        if key.startswith(session_id + "_")
    ]

    for key in keys:

        del store[key]


    return {
        "message": "Chat history cleared successfully"
    }
