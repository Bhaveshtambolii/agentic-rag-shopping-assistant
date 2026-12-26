from urllib import response
import openai
from huggingface_hub import InferenceClient
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, VectorParams, Distance, SparseVectorParams, Modifier, PayloadSchemaType, PointStruct, Document, Prefetch, FusionQuery
from langsmith import traceable,get_current_run_tree
import os,requests
from pydantic import BaseModel,Field
from dotenv import load_dotenv
load_dotenv()
import instructor
import numpy as np
import cohere
from qdrant_client import models
from openai import OpenAI

from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages import convert_to_openai_messages, convert_to_messages
from langgraph.types import Send
from langsmith import traceable,get_current_run_tree

from jinja2 import Template
from typing import Literal, Dict, Any, Annotated, List
from IPython.display import Image, display
from operator import add
from openai import OpenAI

import random
import ast
import inspect
import instructor
import json
import os

import openai
from agents.utils.prompt_management import prompt_template_config
from agents.utils.utils import get_tool_descriptions, format_ai_message

from qdrant_client import QdrantClient
from qdrant_client import models
from qdrant_client.models import Filter, FieldCondition, MatchValue, VectorParams, Distance, SparseVectorParams, Modifier, PayloadSchemaType, PointStruct, Document, Prefetch, FusionQuery

from langsmith import traceable

import os
import requests
from pathlib import Path

client_llm = instructor.from_openai(
    openai.OpenAI(
        api_key=os.environ["OMNI_API_KEY"],
        base_url="http://omniroute:20128/v1/"
    ),
  mode=instructor.Mode.JSON_SCHEMA,
)

API_KEY = os.environ["OMNI_API_KEY"]

url = "http://omniroute:20128/v1/chat/completions"

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
}

client = OpenAI(
    api_key=os.environ["CLOUDFLARE_API_KEY"],
    base_url=(
        f"https://api.cloudflare.com/client/v4/accounts/"
        f"{os.environ['CLOUDFLARE_ACCOUNT_ID']}/ai/v1"
    )
)



@traceable(
        name="embed_query",
        run_type="embedding",
        metadata={"ls_provider":"cloudflare","ls_model_name":"@cf/baai/bge-m3"},
)
def get_embedding(text, model="@cf/baai/bge-m3"):
    response = client.embeddings.create(
        input=text,
        model=model
    )

    current_run = get_current_run_tree()
    if current_run:
        current_run.add_metadata({
        "model_name": model
    })

    return response.data[0].embedding

COLLECTION_NAME = "Amazon-items-collection-01-hybrid-search"

@traceable(
        name="retrieve_data",
        run_type="retriever"
)
def retrieve_data(query, k=5, mode="hybrid"):
    
    if mode not in {"dense", "bm25", "hybrid"}:
        raise ValueError(mode)
    query_embedding = get_embedding(query) if mode != "bm25" else None
    qdrant_client = QdrantClient(url=os.getenv("QDRANT_URL", "http://qdrant:6333"))
    sparse = Document(text=query, model="qdrant/bm25")

    if mode == "hybrid":
        params = dict(prefetch=[
            Prefetch(query=query_embedding, using="embedding", limit=50),
            Prefetch(query=sparse, using="bm25", limit=50),
        ], query=models.RrfQuery(rrf=models.Rrf(weights=[3, 1])))
    else:
        params = dict(query=sparse if mode == "bm25" else query_embedding,
                      using="bm25" if mode == "bm25" else "embedding")
    try:
        results = qdrant_client.query_points(collection_name=COLLECTION_NAME, limit=k, **params)
    finally:
        qdrant_client.close()

    retrived_context_ids = []
    retieved_context = []
    similarity_scores = []
    retrived_context_ratings = []

    products = []
    for result in results.points:
        payload = result.payload or {}
        if not payload.get("parent_asin") or not payload.get("description"):
            continue
        price = payload.get("price")
        try:
            price = float(price)
            if not np.isfinite(price) or price < 0:
                price = None
        except (TypeError, ValueError):
            price = None
        image = payload.get("image")
        products.append({
            "id": str(payload["parent_asin"]),
            "description": str(payload["description"]),
            "price": price,
            "image_url": image if isinstance(image, str) else None,
        })
        retrived_context_ids.append(result.payload["parent_asin"])
        retieved_context.append(result.payload["description"])
        similarity_scores.append(result.score)
        retrived_context_ratings.append(payload.get("average_rating"))

    return {
        "products": products,
        "retrived_context_ids": retrived_context_ids,
        "retrived_context": retieved_context,
        "similarity_scores": similarity_scores,
        "retrived_context_ratings": retrived_context_ratings
    }

cohere_client = cohere.ClientV2()  # create once at module level, reads CO_API_KEY

@traceable(name="rerank_context", run_type="prompt")
def rerank_context(question, ctx, top_n=5):
    if not ctx["retrived_context"]:
        return ctx
    response = cohere_client.rerank(
        model="rerank-v4.0-fast",
        query=question,
        documents=ctx["retrived_context"],
        top_n=min(top_n, len(ctx["retrived_context"])),
    )
    idx = [r.index for r in response.results]

    keys = ["retrived_context", "retrived_context_ids", "retrived_context_ratings", "products"]
    out = {k: [ctx[k][i] for i in idx] for k in keys}
    out["similarity_scores"] = [r.relevance_score for r in response.results]
    return out  # new dict, input is not mutated

@traceable(
        name="process_retrived_context",
        run_type="prompt"
)
def process_context(context):
    formated_context=""

    for id,chunk,rating in zip(context["retrived_context_ids"],context["retrived_context"],context["retrived_context_ratings"]):
        formated_context+=f"- ID:{id},rating:{rating},description:{chunk}\n"

    return formated_context

def get_formated_context(query:str,top_k:int=5)->str:
    """Get the top k context, each representing an inventory item for a given query.
        
        Args:
            query: The query to get the top k context for
            top_k: The number of context chunks to retrieve, works best with 5 or more
        
        Returns:
            A string of the top k context chunks with IDs and average ratings prepending each chunk, each representing an inventory item for a given query.
    """
    return search_with_evidence(query, top_k)[0]


def search_with_evidence(query: str, top_k: int = 5):
    """Keep per-call evidence separate from the text shown to the model."""
    context = retrieve_data(query, k=30)
    ranked = rerank_context(query, context, top_n=top_k)
    return process_context(ranked), {
        "query": query,
        "retrieved_context_ids": context["retrived_context_ids"],
        "reranked_context_ids": ranked["retrived_context_ids"],
        "contexts": ranked["retrived_context"],
    }
