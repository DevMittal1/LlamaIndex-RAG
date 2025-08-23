# file: agent_fact_memory_correct.py

import uuid
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.tools import FunctionTool
from .storenindexs import gemini_llm, qdrant_client_1, embed_model, MEMORY_COLLECTION_NAME

# -------------------------------
# Store facts tool
# -------------------------------

async def store_facts_tool(user_id: str, facts: str):
    """
    Generate embedding for facts and store in memory_vector_store with user_id metadata.
    """
    vector = embed_model.get_text_embedding(facts)
    point_id = str(uuid.uuid4())

    qdrant_client_1.upsert(
        collection_name="memory_store_new",
        points=[{
            "id": point_id,
            "vector": vector,
            "payload": {"user_id": user_id, "fact": facts}
        }]
    )
    return f"Stored facts for {user_id}: {facts}"


store_facts = FunctionTool.from_defaults(
    fn=store_facts_tool,
    name="store_facts",
    description="Stores extracted facts into the vector store along with user_id."
)

# -------------------------------
# Fact-extraction agent
# -------------------------------

system_prompt = """
Extract key factual information from this user query.
Use the 'store_facts' tool to store the facts with the user_id.
<user_id> {user_id} <user_id>
"""

fact_agent = FunctionAgent(
    tools=[store_facts],
    llm=gemini_llm,
    system_prompt=system_prompt,
)

# -------------------------------
# Handle user query
# -------------------------------

async def handle_user_query(user_msg: str, user_id: str):
    """
    Sends user query to agent, extracts facts, stores in memory_vector_store.
    """
    return await fact_agent.run(user_msg, user_id=user_id)


# -------------------------------
# Recall facts tool
# -------------------------------

async def recall_facts_tool(user_id: str, query: str, top_k: int = 5):
    """
    Retrieve semantically relevant facts for a user from Qdrant.
    """
    query_vec = embed_model.get_text_embedding(query)

    hits = await qdrant_client_1.search(
        collection_name=MEMORY_COLLECTION_NAME,
        query_vector=query_vec,
        limit=top_k,
        with_payload=True
    )

    return [h.payload.get("fact") for h in hits if h.payload.get("user_id") == user_id]


recall_facts = FunctionTool.from_defaults(
    fn=recall_facts_tool,
    name="recall_facts",
    description="Retrieve previously stored facts for a given user from Qdrant."
)
