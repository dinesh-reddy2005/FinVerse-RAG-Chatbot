
from langchain_core.runnables import RunnableLambda

from src.config import retriever

from src.chains import (
    intent_chain,
    contextualize_chain,
    document_answer_chain,
    history_answer_chain,
    general_chain
)


# Available Finverse Roles
ROLES = ["admin", "analyst", "customer"]


# Insufficient Information Response
FALLBACK_RESPONSE = (
    "I don't have sufficient information in the available "
    "Finverse data to answer this question. Please check "
    "the authorized data source or provide the relevant "
    "reporting period."
)


# Retrieve Documents from Supabase
def retrieve_documents(inputs):

    question = inputs["input"]
    chat_history = inputs["chat_history"]
    role = inputs["role"]


    # Step 1: Rewrite contextual question
    standalone_question = contextualize_chain.invoke(
        {
            "input": question,
            "chat_history": chat_history
        }
    )

    print("\nRewritten Question:", standalone_question)


    # Step 2: Retrieve relevant documents
    # The retriever is configured in src/config.py
    # and now connects to Supabase Vector Store.

    documents = retriever.invoke(standalone_question)


    # Step 3: Check retrieved documents
    if not documents:

        print("No relevant documents found in Supabase.")

        return FALLBACK_RESPONSE


    # Step 4: Combine retrieved document chunks
    context = "\n\n".join(
        document.page_content
        for document in documents
        if document.page_content
    )


    # Step 5: Validate context
    if not context.strip():

        return FALLBACK_RESPONSE


    # Step 6: Generate grounded answer
    answer = document_answer_chain.invoke(
        {
            "input": standalone_question,
            "context": context,
            "role": role
        }
    )


    return answer


# Route Request
def route_request(inputs):

    question = inputs["input"].strip()
    chat_history = inputs["chat_history"]
    role = inputs["role"].lower().strip()


    # Step 1: Validate Role
    if role not in ROLES:

        return "Access denied. Invalid Finverse role."


    # Step 2: Validate Question
    if not question:

        return "Please enter a question."


    print("\nUser Role:", role)
    print("User Question:", question)


    # Step 3: Classify Intent
    intent = intent_chain.invoke(
        {
            "input": question,
            "chat_history": chat_history
        }
    ).strip().upper()


    print("Detected Intent:", intent)


    # Step 4: Document Route
    if intent == "DOCUMENT":

        return retrieve_documents(inputs)


    # Step 5: History Route
    elif intent == "HISTORY":

        return history_answer_chain.invoke(
            {
                "input": question,
                "chat_history": chat_history
            }
        )


    # Step 6: General Conversation Route
    elif intent == "GENERAL":

        return general_chain.invoke(
            {
                "input": question,
                "chat_history": chat_history
            }
        )


    # Step 7: Default Route
    else:

        return general_chain.invoke(
            {
                "input": question,
                "chat_history": chat_history
            }
        )


# Advanced RAG Chain
rag_chain = RunnableLambda(route_request)
