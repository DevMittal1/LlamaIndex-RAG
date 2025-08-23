from fastapi import FastAPI
from pydantic import BaseModel
from src.agentworkflow import answer_user_query

# -------------------------------
# FastAPI service setup
# -------------------------------

app = FastAPI(title="Content Analysis API", description="API for querying the ContentAgent", version="1.0")

# -------------------------------
# Request and Response Models
# -------------------------------

class AnalyzeRequest(BaseModel):
    session_id: str
    query: str
    user_id: str = "user1"

class AnalyzeMemoryRequest(BaseModel):
    session_id: str

class AnalyzeResponse(BaseModel):
    response: str

# -------------------------------
# API Endpoints
# -------------------------------

@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(req: AnalyzeRequest):
    """
    Handles user queries and returns responses from the ContentAgent.
    """
    result = await answer_user_query(user_msg=req.query, session_id=req.session_id, user_id=req.user_id)
    return AnalyzeResponse(response=str(result))

# -------------------------------
# Run server
# -------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
