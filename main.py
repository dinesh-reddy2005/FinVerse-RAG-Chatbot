
from langchain_core.messages import HumanMessage, AIMessage

from src.rag_pipeline import rag_chain


# Chat History
chat_history = []


# Available Roles
roles = ["admin", "analyst", "customer"]

print("Available Roles:", roles)

role = input("Enter your role: ").strip().lower()


# Role Validation
if role not in roles:

    print("Invalid role")
    exit()


print("\nFinverse RAG Chatbot Started")
print("Type 'exit' to stop")
print("Type 'clear' to clear conversation history")


# Chat Loop
while True:

    question = input("\nYou: ").strip()


    # Exit
    if question.lower() == "exit":

        print("Chatbot stopped")
        break


    # Clear History
    if question.lower() == "clear":

        chat_history.clear()

        print("Conversation history cleared")
        continue


    # Empty Question
    if not question:

        continue


    # Invoke RAG Chain
    answer = rag_chain.invoke(
        {
            "input": question,
            "chat_history": chat_history[-10:],
            "role": role
        }
    )


    # Display Answer
    print("\nFinverse AI:", answer)


    # Save History
    chat_history.append(
        HumanMessage(content=question)
    )

    chat_history.append(
        AIMessage(content=answer)
    )
