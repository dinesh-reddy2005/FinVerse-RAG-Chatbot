
from pathlib import Path
import os

from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_groq import ChatGroq

from supabase import create_client


# ==================================================
# PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env from project root
load_dotenv(BASE_DIR / ".env")


# ==================================================
# SUPABASE CONFIGURATION
# ==================================================

SUPABASE_URL = os.getenv("SUPABASE_URL")

SUPABASE_KEY = (
    os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    or os.getenv("SUPABASE_KEY")
)

SUPABASE_TABLE_NAME = "documents"
SUPABASE_QUERY_NAME = "match_documents"

if not SUPABASE_URL or not SUPABASE_KEY:
    raise ValueError(
        "Supabase credentials are missing.\n"
        "Add SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY "
        "to your project .env file."
    )

# Create Supabase client
supabase_client = create_client(
    SUPABASE_URL,
    SUPABASE_KEY
)


# ==================================================
# EMBEDDING MODEL
# ==================================================

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL_NAME
)


# ==================================================
# SUPABASE VECTOR STORE
# ==================================================

vectorstore = SupabaseVectorStore(
    client=supabase_client,
    embedding=embeddings,
    table_name=SUPABASE_TABLE_NAME,
    query_name=SUPABASE_QUERY_NAME
)


# ==================================================
# RETRIEVER
# ==================================================

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)


# ==================================================
# GROQ LLM
# ==================================================

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing from your .env file."
    )

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=GROQ_API_KEY
)


# ==================================================
# CONFIGURATION TEST
# ==================================================

print("Finverse configuration loaded successfully.")
print("Vector database: Supabase")
print(f"Embedding model: {EMBEDDING_MODEL_NAME}")
print(f"Supabase table: {SUPABASE_TABLE_NAME}")
