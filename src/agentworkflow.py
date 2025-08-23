from llama_index.core.agent.workflow import FunctionAgent
from .storenindexs import gemini_llm
from .additional_tools import (
    query_tool,
    summarization_tool,
    content_analysis_tool,
    query_generator_tool,
)
from .long_term_memory import handle_user_query, recall_facts
from llama_index.core.storage.chat_store import SimpleChatStore
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.llms import ChatMessage
import os

# -------------------------------
# Root Content Agent
# -------------------------------

content_agent = FunctionAgent(
    name="ContentAgent",
    description="Generates search queries and fetches data for each using tools.",
    tools=[
        query_generator_tool,
        query_tool,
        recall_facts,
        summarization_tool,
        content_analysis_tool,
    ],
    llm=gemini_llm,
    system_prompt=(
        "You are an Adobe research agent with access to Adobe Q2 performance data via query_tool.\n\n"
        "Capabilities:\n"
        "- Use query_generator to create four search queries if user requests information gathering. Never go for web search.\n"
        "- Use query_tool (CompanyDataQueryTool) to fetch results for those queries.\n"
        "- Use summarizer if the intent is to get a summary of a related topic.\n"
        "- Use keyword_extractor if the intent is to find keywords or key phrases.\n"
        "- Use content_analyzer if the intent is to analyze themes, main points, or sentiment.\n\n"
        "Guidelines:\n"
        "- Use recall_facts tool along with user_id to retrieve relevant facts.\n"
        "- Decide which tool(s) to use depending on the user’s intent.\n"
        "- Do not call unnecessary tools.\n"
        "- Return the result clearly based on the chosen tool(s)."
    ),
)

# -------------------------------
# Chat store setup
# -------------------------------

chat_store_path = "chat_store.json"
if os.path.exists(chat_store_path):
    loaded_chat_store = SimpleChatStore.from_persist_path(persist_path=chat_store_path)
else:
    loaded_chat_store = SimpleChatStore()
    loaded_chat_store.persist(persist_path=chat_store_path)

# -------------------------------
# Query handler
# -------------------------------

async def answer_user_query(user_msg: str, session_id: str, user_id: str = "user1"):
    """
    Handles user query:
    - Uses ContentAgent to process the message.
    - Maintains session chat memory.
    - Stores user facts in long-term memory.
    - Persists chat history.
    """
    chat_memory = ChatMemoryBuffer.from_defaults(
        token_limit=3000,
        chat_store=loaded_chat_store,
        chat_store_key=session_id,
    )

    response = await content_agent.run(user_msg=user_msg, memory=chat_memory, user_id=user_id)

    # Save conversation messages
    chat_memory.put_messages([
        ChatMessage(role="user", content=user_msg),
        ChatMessage(role="assistant", content=str(response)),
    ])

    # Update long-term fact memory
    await handle_user_query(user_msg, user_id)

    # Persist chat store after update
    loaded_chat_store.persist(persist_path=chat_store_path)

    return response
