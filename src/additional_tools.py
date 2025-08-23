from llama_index.core import Document, RAKEKeywordTableIndex, DocumentSummaryIndex, PromptTemplate
from llama_index.core.tools import QueryEngineTool, FunctionTool
from .storenindexs import gemini_llm, embed_model, rag_query_engine, qdrant_reader, RAG_COLLECTION_NAME

# -------------------------------
# Tool creation functions
# -------------------------------

def create_keyword_tool(text: str) -> QueryEngineTool:
    """
    Create a keyword extraction tool using RAKE on top of retrieved documents.
    """
    query_vector = embed_model.get_text_embedding(text)
    documents = qdrant_reader.load_data(collection_name=RAG_COLLECTION_NAME, query_vector=query_vector, limit=5)
    keyword_index = RAKEKeywordTableIndex.from_documents(documents)
    qe = keyword_index.as_query_engine()
    return QueryEngineTool.from_defaults(
        query_engine=qe,
        name="keyword_extractor",
        description="Extract keywords and key phrases from text."
    )


def create_summarization_tool(text: str) -> QueryEngineTool:
    """
    Create a summarization tool using DocumentSummaryIndex on top of retrieved documents.
    """
    query_vector = embed_model.get_text_embedding(text)
    documents = qdrant_reader.load_data(collection_name=RAG_COLLECTION_NAME, query_vector=query_vector, limit=5)
    summary_index = DocumentSummaryIndex.from_documents(documents, llm=gemini_llm, embed_model=embed_model)
    qe = summary_index.as_query_engine()
    return QueryEngineTool.from_defaults(
        query_engine=qe,
        name="summarizer",
        description="Generate a concise summary of the text."
    )


def create_content_analysis_tool(text: str) -> QueryEngineTool:
    """
    Create a content analysis tool to extract themes, main points, and sentiment.
    """
    query_vector = embed_model.get_text_embedding(text)
    documents = qdrant_reader.load_data(collection_name=RAG_COLLECTION_NAME, query_vector=query_vector, limit=5)
    analysis_index = DocumentSummaryIndex.from_documents(documents, llm=gemini_llm)
    qe = analysis_index.as_query_engine()
    return QueryEngineTool.from_defaults(
        query_engine=qe,
        name="content_analyzer",
        description="Analyze themes, main points, and sentiment of the text."
    )


# -------------------------------
# Wrapper functions for tools
# -------------------------------

def keyword_extraction_fn(text: str) -> str:
    return create_keyword_tool(text).query_engine.query(text)


def summarization_fn(text: str) -> str:
    return create_summarization_tool(text).query_engine.query(text)


def content_analysis_fn(text: str) -> str:
    return create_content_analysis_tool(text).query_engine.query(text)


# -------------------------------
# Company data query function
# -------------------------------

def query_company_data(query: str) -> str:
    """
    Query the company knowledge base using RAG engine.
    """
    response = rag_query_engine.query(query)
    return str(response)


# -------------------------------
# Query generation using LLM
# -------------------------------

query_gen_prompt = PromptTemplate(
    "You are a helpful assistant that generates multiple search queries based on a "
    "single input query. Generate {num_queries} search queries, one on each line, "
    "related to the following input query:\nQuery: {query}\nQueries:"
)


def generate_queries(query: str, num_queries: int = 4):
    """
    Generate multiple search queries from a single input using the LLM.
    """
    response = gemini_llm.predict(query_gen_prompt, num_queries=num_queries, query=query)
    return response.split("\n")


# -------------------------------
# FunctionTools for agent
# -------------------------------

query_generator_tool = FunctionTool.from_defaults(
    fn=generate_queries,
    name="query_generator",
    description="Generate four search queries from a single input."
)

query_tool = FunctionTool.from_defaults(
    query_company_data,
    name="CompanyDataQueryTool",
    description="Query company data for specific information."
)

keyword_extraction_tool = FunctionTool.from_defaults(
    keyword_extraction_fn,
    name="keyword_extractor",
    description="Extract keywords and key phrases from text."
)

summarization_tool = FunctionTool.from_defaults(
    summarization_fn,
    name="summarizer",
    description="Generate a concise summary of the text."
)

content_analysis_tool = FunctionTool.from_defaults(
    content_analysis_fn,
    name="content_analyzer",
    description="Analyze themes, main points, and sentiment of the text."
)
