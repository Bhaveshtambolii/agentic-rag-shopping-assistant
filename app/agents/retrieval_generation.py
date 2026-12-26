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

BASE_DIR = Path(__file__).resolve().parent  # /app/app/agents
PROMPT_PATH = BASE_DIR / "prompts" / "retrieval_generation.yaml"

class RAGUsedContext(BaseModel):
    id: str = Field(description="The ID of the product used to answer the question.")
    description: str = Field(
        default="",
        description="1-2 sentence description of the product, including its name.",
    )

class RAGGenrationCompletion(BaseModel):
    answer: str = Field(description="The answer to the question.")
    references: list[RAGUsedContext] = Field(description="The list of items used to answer the question.")





@traceable(name="build_prompt", run_type="prompt")
def build_prompt(preprocessed_context, question):
    template = prompt_template_config(str(PROMPT_PATH), "retrieval_generation")
    prompt = template.render(preprocessed_context=preprocessed_context, question=question)
    print(prompt)   # temporary debug line
    return prompt

@traceable(
        name="generate_response",
        run_type="llm",
        metadata={"ls_provider":"openai","ls_model_name":"openai/gpt-oss-120b"}
)
def generate_response(prompt):
        response, raw_response = client_llm.create_with_completion(
        model="groq/openai/gpt-oss-120b",
        messages=[{"role": "system", "content": prompt}],
        temperature=0.2,
        response_model=RAGGenrationCompletion,
        )
        return response

@traceable(
        name="rag_pipeline"
)
def rag_pipeline(question,qdrant_client,top_k=5):
    retrived_context = retrieve_data(question, qdrant_client, k=30)   # wide candidate pool
    reranked_context = rerank_context(question, retrived_context, top_n=top_k)
    preprocessed_context = process_context(reranked_context)
    prompt=build_prompt(preprocessed_context,question)
    answer=generate_response(prompt)

    final_result = {
        "question": question,
        "answer": answer.answer,
        "references": answer.references,
        "retrived_context_ids": reranked_context["retrived_context_ids"],
        "retrived_context": reranked_context["retrived_context"],
        "similarity_scores": reranked_context["similarity_scores"],
    }

    return final_result

from qdrant_client.models import Filter, FieldCondition, MatchAny

COLLECTION_NAME = "Amazon-items-collection-01-hybrid-search"


def rag_pipeline_wapper(question, top_k=5):
    qdrant_client = QdrantClient(url="http://qdrant:6333")

    result = rag_pipeline(question, qdrant_client, top_k)

    references = result.get("references", [])
    ids = list(dict.fromkeys(item.id for item in references))

    used_context = []

    if ids:
        points, _ = qdrant_client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=Filter(
                must=[FieldCondition(key="parent_asin", match=MatchAny(any=ids))]
            ),
            limit=len(ids),
            with_payload=True,
        )
        by_id = {p.payload["parent_asin"]: p.payload for p in points}

        seen = set()
        for item in references:
            payload = by_id.get(item.id)
            if not payload or item.id in seen:
                continue
            seen.add(item.id)

            used_context.append({
                "image_url": payload.get("image"),
                "price": payload.get("price"),
                "description": item.description or (payload.get("description") or "")[:200],
            })

    return {
        "answer": result["answer"],
        "used_context": used_context,
    }