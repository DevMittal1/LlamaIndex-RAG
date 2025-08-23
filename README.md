# ContentAgent AI System

**ContentAgent** is a conversational AI platform designed to extract, store, and analyze information using **LlamaIndex**, **Qdrant**, and **Google Gemini LLMs**. It combines **short-term chat memory** and **long-term fact memory** to provide intelligent responses, content summarization, keyword extraction, and comprehensive content analysis.

---

## Features

* **ContentAgent**: The main AI agent that handles user queries and determines which tools to apply based on intent.
* **Query Tools**:

  * `query_generator`: Creates multiple search queries from a single user input.
  * `query_tool`: Retrieves company-specific data.
  * `summarization_tool`: Produces concise summaries of text.
  * `keyword_extractor`: Extracts keywords and key phrases.
  * `content_analyzer`: Analyzes themes, key points, and sentiment.
* **Memory Management**:

  * Short-term chat memory stored in `SimpleChatStore`.
  * Long-term fact memory stored in `QdrantVectorStore`.
* **API Interface**:

  * FastAPI-based REST API for sending queries and receiving responses.
* **Fact Storage & Retrieval**:

  * `store_facts_tool`: Extracts and stores facts along with `user_id`.
  * `recall_facts_tool`: Retrieves relevant facts for a user.

---

## Architecture Overview

```
User -> FastAPI API -> ContentAgent -> [RAG Tools/Query Tools/Memory Tools]
        |-> Short-Term Chat Memory
        |-> Long-Term Memory (Qdrant)
```

* **LLM**: Gemini LLM (`gemini_llm`) handles reasoning, summarization, and query generation.
* **Vector Store**: Qdrant stores embeddings for long-term facts.
* **Chat Memory**: Persists conversation sessions for contextual understanding.

---

## Prerequisites

* Python 3.12 or higher
* `uv` installed ([uv installation guide](https://astral.sh/uv/))

---

## Setup

1. **Clone the repository**

```bash
git clone -b master --single-branch https://github.com/DevMittal1/LlamaIndex-RAG.git
cd LlamaIndex-RAG
```

2. **Sync environment and dependencies**

This creates a virtual environment, installs dependencies from `pyproject.toml` or imported requirements, and locks them.

```bash
uv sync
```

3. **Set up environment variables**

```bash
cp env.example .env
```

* Required variables:

  * `QDRANT_URL` and `QDRANT_API_KEY` for Qdrant access
  * API keys for Gemini LLM embedding and generation

4. **Run the FastAPI server**

```bash
uv run main.py
```

5. **Run the Streamlit interface**

```bash
streamlit run streamlit_app.py
```

---

## File Structure

```
├── src/
│   ├── storenindexs.py        # LLM, embeddings, Qdrant clients
│   ├── additional_tools.py    # Tool wrappers (query, summarization, analysis)
│   ├── long_term_memory.py    # Fact storage and retrieval
│   ├── agentworkflow.py       # Main ContentAgent query handling
│   └── agent_fact_memory_correct.py # Memory agent setup
├── main.py                    # FastAPI service entry point
├── streamlit_app.py
├── README.md
└── pyproject.toml
```

---

## Usage

### FastAPI Server

```bash
uv run main.py
```

* Access API docs at: `http://localhost:8000/docs`

### API Endpoint

#### `POST /analyze`

**Request:**

```json
{
  "session_id": "session123",
  "user_id": "user1",
  "query": "Summarize Adobe Q2 performance"
}
```

**Response:**

```json
{
  "response": "Generated summary or answer from ContentAgent"
}
```

---

## Tool Usage

* **Store facts**: Automatically handled by ContentAgent.
* **Recall facts**: Use `recall_facts_tool` to fetch user-specific stored facts.
* **Summarization**: Summarizes retrieved documents or content.
* **Keyword extraction**: Extracts important keywords and phrases.
* **Content analysis**: Provides thematic, main-point, and sentiment insights.

---

## Notes

* Persistent chat memory is stored in `chat_store.json`.
* Long-term facts are stored in Qdrant (`memory_store_new` collection).
* All LLM calls are asynchronous for faster processing.

---

## Future Enhancements

* Add `/recall` API endpoint for long-term facts retrieval.
* Implement role-based conversational flows.
* Expand toolset for multi-step reasoning and proactive recommendations.
* Integrate additional LLMs for redundancy and fallback.

---

## License

This project is licensed under the MIT License.

---

## Contact

For issues or feature requests, please open an issue on GitHub.

---

## Example User Queries

```
1. How did Adobe perform financially in Q2 2025?
   - What was the year-over-year growth in revenue and EPS?
   - How does that compare to Q1 2025?

2. What guidance has Adobe provided for FY25?
   - Did they raise or lower their outlook?
   - How does it compare with analyst expectations?

3. What role did AI play in Adobe’s Q2 performance?
   - Which products were most impacted by AI integration?
   - Any customer adoption metrics shared?

4. How is Adobe positioning GenStudio in the market?
   - Key AI features differentiating it from competitors?
   - Any early case studies or success stories?

5. Which major companies adopted Adobe solutions in Q2 2025?
   - Industry concentration?
   - Contribution to Adobe’s ARR growth?

6. How widely is Firefly being used?
   - Total generations by users this quarter?
   - Monetization strategy?

7. What partnerships did Adobe highlight in Q2 2025?
   - How do these enhance AI capabilities?
   - Any revenue-sharing or co-innovation plans?

8. What announcements were made at Cannes Lions?
   - Which brands are piloting AI marketing tools?
   - How is success measured for these pilots?
```

---