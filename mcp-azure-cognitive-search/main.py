from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from azure.search.documents import SearchClient
from azure.core.credentials import AzureKeyCredential
import os
from fastmcp import FastMCP

# --- FastAPI App ---
app = FastAPI(title="Azure Search MCP Service")

# --- MCP Setup ---
mcp = FastMCP("azure-search-mcp")

# Create the MCP HTTP sub-app and mount it
app.mount("/mcp", mcp.http_app())

# --- Azure Search Config ---
AZURE_SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT")
AZURE_SEARCH_INDEX = os.getenv("AZURE_SEARCH_INDEX")
AZURE_SEARCH_KEY = os.getenv("AZURE_SEARCH_KEY")

if not (AZURE_SEARCH_ENDPOINT and AZURE_SEARCH_INDEX and AZURE_SEARCH_KEY):
    raise ValueError("Missing one or more required Azure Search environment variables.")

# Create the client
search_client = SearchClient(
    endpoint=AZURE_SEARCH_ENDPOINT,
    index_name=AZURE_SEARCH_INDEX,
    credential=AzureKeyCredential(AZURE_SEARCH_KEY)
)

# --- Models ---
class SearchRequest(BaseModel):
    query: str
    top: int | None = 5

class SearchResponse(BaseModel):
    results: list[dict]

# --- REST Endpoint ---
@app.post("/search", response_model=SearchResponse)
def search_api(request: SearchRequest):
    try:
        results = search_client.search(search_text=request.query, top=request.top)
        docs = [doc for doc in results]
        return SearchResponse(results=docs)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- MCP Tool ---
@mcp.tool()
def azure_search(query: str, top: int = 5) -> list[dict]:
    """
    Perform a semantic or keyword search on the Azure Cognitive Search index.
    """
    results = search_client.search(search_text=query, top=top)
    return [doc for doc in results]
