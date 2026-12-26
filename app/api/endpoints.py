from fastapi import FastAPI,Request,APIRouter
from api.models import RAGRequest,RAGResponse,RAGUsedContext
from agents.graph import rag_agent_wapper
from qdrant_client import QdrantClient
import instructor

from api.core.config import config

import logging

#Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s-%(name)s-%(levelname)s-%(message)s"
)
logger=logging.getLogger(__name__)



rag_router=APIRouter()

app=FastAPI()

@rag_router.post("/")
def rag(
    request:Request,
    payload:RAGRequest
) -> RAGResponse:
    
    result=rag_agent_wapper(payload.query)
    return RAGResponse(
        request_id=request.state.request_id,
        answer=result["answer"],
        used_context=result["used_context"],
    )

api_router=APIRouter()
api_router.include_router(rag_router,prefix="/rag",tags=["RAG"])