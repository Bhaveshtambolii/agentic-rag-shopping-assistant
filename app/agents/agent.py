from pathlib import Path
import logging
import os
import re

import openai
import instructor
from langsmith import traceable
from openai import OpenAI
from pydantic import BaseModel

from agents.utils.prompt_management import prompt_template_config
from agents.utils.utils import format_ai_message
from typing import List, Dict, Any
from langchain_core.messages import convert_to_openai_messages, convert_to_messages


from jinja2 import Template
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent  # /app/app/agents
PROMPT_PATH_INTENT_ROUTER = BASE_DIR / "prompts" / "intent_router_agent.yaml"
PROMPT_PATH_QA = BASE_DIR / "prompts" / "qa_agent.yaml"

logger = logging.getLogger(__name__)


class IntentRouterResponse(BaseModel):
    question_relevant: bool
    answer: str

class ToolCall(BaseModel):
    name: str
    arguments: dict

class RAGUsedContext(BaseModel):
    id: str = Field(description="ID of the item used to answer the question")
    description: str = Field(description="Short description of the item used to answer the question")

class AgentResponse(BaseModel):
    answer: str
    references: list[RAGUsedContext] = Field(description="List of items used to answer the question")
    final_answer: bool = False
    tool_calls: List[ToolCall] = []



@traceable(
    name="agent_node",
    run_type="llm",
    metadata={"ls_provider": "openai", "ls_model_name": "glm-4.7-flash"}
)
def agent_node(state)->dict:
    prompt_template = prompt_template_config(str(PROMPT_PATH_QA), "qa_agent")
    prompt=prompt_template.render(available_tools=state.available_tools)

    messages = state.messages

    conversation = []

    for message in messages:
        conversation.append(convert_to_openai_messages(message))
    client_llm = instructor.from_openai(
    openai.OpenAI(
        api_key=os.environ["OMNI_API_KEY"],
        base_url=os.getenv("OMNI_BASE_URL", "http://omniroute:20128/v1/")
        )
    )
    response,raw_responce=client_llm.create_with_completion(
         model="cf/@cf/zai-org/glm-4.7-flash",
         response_model=AgentResponse,
         messages=[{"role": "system","content":prompt},*conversation],
         temperature=0.5,
    )
    ai_message=format_ai_message(response)
    return{
        "token_counts": [getattr(getattr(raw_responce, "usage", None), "total_tokens", None)],
        "messages":[ai_message],
        "tool_calls":response.tool_calls,
        "answer": response.answer,
        "iteration": state.iteration + 1,
        "final_answer": response.final_answer,
        "references": response.references
    }


@traceable(
    name="route_intent",
    run_type="llm",
    metadata={"ls_provider": "openai", "ls_model_name": "glm-4.7-flash"}
)
def intent_router_node(state) -> dict:

    prompt_template = prompt_template_config(str(PROMPT_PATH_INTENT_ROUTER), "intent_router_agent")
    prompt = prompt_template.render(
        query=state.messages
    )

    client_llm = instructor.from_openai(
        openai.OpenAI(
            api_key=os.environ["OMNI_API_KEY"],
            base_url=os.getenv("OMNI_BASE_URL", "http://omniroute:20128/v1/")
            )
        )
    response,raw_responce=client_llm.create_with_completion(
             model="cf/@cf/zai-org/glm-4.7-flash",
             response_model=IntentRouterResponse,
             messages=[{"role": "system", "content": prompt}],
             temperature=0.5,
    )
 
    return {
        "token_counts": [getattr(getattr(raw_responce, "usage", None), "total_tokens", None)],
        "question_relevant": response.question_relevant,
        "answer": response.answer
    }