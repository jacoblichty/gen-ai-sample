from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
from openai import AzureOpenAI
from fastmcp import FastMCP

# Initialize FastAPI with MCP
app = FastAPI(title="Azure OpenAI MCP Service")
mcp_app = FastMCP(app)

# Configure Azure OpenAI client
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")

client = AzureOpenAI(
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_KEY,
    api_version="2024-10-01-preview"
)

# Pydantic model for request body
class ChatRequest(BaseModel):
    prompt: str

class ChatResponse(BaseModel):
    response: str

@app.get("/")
def root():
    return {"status": "ok", "service": "Azure OpenAI MCP API"}

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Simple chat endpoint backed by Azure OpenAI."""
    try:
        completion = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=[{"role": "user", "content": request.prompt}],
        )
        reply = completion.choices[0].message.content
        return ChatResponse(response=reply)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Register the MCP route — this exposes the model via the MCP standard
@mcp_app.model("azure-openai")
def azure_openai_model(prompt: str) -> str:
    """MCP model interface for Azure OpenAI."""
    completion = client.chat.completions.create(
        model=AZURE_OPENAI_DEPLOYMENT,
        messages=[{"role": "user", "content": prompt}],
    )
    return completion.choices[0].message.content
