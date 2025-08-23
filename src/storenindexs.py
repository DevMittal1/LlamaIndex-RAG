import os
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.readers.qdrant import QdrantReader
import dotenv

dotenv.load_dotenv()

# -------------------------------
# Qdrant client and collection setup
# -------------------------------

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
MEMORY_COLLECTION_NAME = os.getenv("MEMORY_COLLECTION_NAME")
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME")
EMBED_MODEL_API_KEY = os.getenv("EMBED_MODEL_API_KEY")
RAG_COLLECTION_NAME = os.getenv("RAG_COLLECTION_NAME")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME")
LLM_MODEL_API_KEY = os.getenv("LLM_MODEL_API_KEY")

qdrant_client_1 = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


# Create memory collection if it doesn't exist
if not qdrant_client_1.collection_exists(MEMORY_COLLECTION_NAME):
    qdrant_client_1.create_collection(
        collection_name=MEMORY_COLLECTION_NAME,
        vectors_config=VectorParams(size=768, distance=Distance.COSINE),
    )
    print(f"Collection '{MEMORY_COLLECTION_NAME}' is now created/ready.")

qdrant_reader = QdrantReader(url=QDRANT_URL, api_key=QDRANT_API_KEY)

# -------------------------------
# Embeddings and vector stores
# -------------------------------

embed_model = GeminiEmbedding(
    model_name=EMBED_MODEL_NAME,
    api_key=EMBED_MODEL_API_KEY,
    title="dwelfi_assignment"
)

rag_vector_store = QdrantVectorStore(client=qdrant_client_1, collection_name=RAG_COLLECTION_NAME)

rag_index = VectorStoreIndex.from_vector_store(
    vector_store=rag_vector_store,
    embed_model=embed_model
)

# -------------------------------
# LLM setup
# -------------------------------

gemini_llm = GoogleGenAI(
    model=LLM_MODEL_NAME,
    api_key=LLM_MODEL_API_KEY
)

rag_query_engine = rag_index.as_query_engine(llm=gemini_llm)