
# This file loads the PDF, splits it into chunks,
# creates embeddings, and stores them in Supabase.

# Step 1: Load the PDF
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("data/Finverse_RAG_Knowledge_Base.pdf")
documents = loader.load()

print(f"PDF loaded successfully. Pages: {len(documents)}")


# Step 2: Split documents into chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

print(f"Total chunks created: {len(chunks)}")


# Step 3: Load embeddings and Supabase client
from src.config import (
    embeddings,
    supabase_client,
    SUPABASE_TABLE_NAME,
    SUPABASE_QUERY_NAME
)


# Step 4: Store documents in Supabase
from langchain_community.vectorstores import SupabaseVectorStore

vectorstore = SupabaseVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    client=supabase_client,
    table_name=SUPABASE_TABLE_NAME,
    query_name=SUPABASE_QUERY_NAME
)
print("Successfully stored document embeddings in Supabase!")

