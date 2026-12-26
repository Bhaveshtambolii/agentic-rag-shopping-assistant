import logging

from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Annotated
from qdrant_client.models import Filter, FieldCondition, MatchAny
from agents.agent import RAGUsedContext, agent_node, intent_router_node,ToolCall
from agents.tools import get_formated_context, search_with_evidence, COLLECTION_NAME
from langchain_core.tools import StructuredTool
from agents.utils.utils import get_tool_descriptions, format_ai_message
from langgraph.prebuilt import ToolNode
from qdrant_client import QdrantClient
from operator import add


logger = logging.getLogger(__name__)


class State(BaseModel):
    messages: Annotated[List[Any], add] = []
    question_relevant: bool = False
    message: str = ""
    iteration: int = 0
    answer: str = ""
    available_tools: List[Dict[str, Any]] = []
    tool_calls: List[ToolCall] = []
    final_answer: bool = False
    references: Annotated[List[RAGUsedContext], add] = []
    retrieved_context_ids: Annotated[List[str], add] = []
    reranked_context_ids: Annotated[List[str], add] = []
    searches: Annotated[List[dict], add] = []
    token_counts: Annotated[List[int | None], add] = []

## Edges

def tool_router(state:State)->dict:

    if state.final_answer:
        return "end"
    elif state.iteration>2:
        return "end"
    elif len(state.tool_calls)>0:
        return "tools"
    else:
        return "end"

def intent_router_conditional_edges(state: State) -> str:

    if state.question_relevant:
        return "agent_node"
    else:
        return "end"

## Workflow
workflow = StateGraph(State)

tools = [get_formated_context]
tool_node = ToolNode([StructuredTool.from_function(
    search_with_evidence, name=get_formated_context.__name__,
    description=get_formated_context.__doc__, response_format="content_and_artifact",
)])
tool_descriptions = get_tool_descriptions(tools)

def run_tools(state: State, config):
    result = tool_node.invoke(state, config=config)
    calls = [m.artifact for m in result["messages"] if m.artifact]
    return {
        "messages": result["messages"],
        "searches": calls,
        **{key: [i for call in calls for i in call[key]]
           for key in ("retrieved_context_ids", "reranked_context_ids")},
    }

workflow.add_node("tool_node", run_tools)
workflow.add_node("agent_node", agent_node)
workflow.add_node("intent_router_node", intent_router_node)

workflow.add_edge(START, "intent_router_node")

workflow.add_conditional_edges(
    "intent_router_node",   
    intent_router_conditional_edges,
    {
        "agent_node": "agent_node",
        "end": END
    }
)


workflow.add_conditional_edges(
    "agent_node",   
    tool_router,
    {
        "tools": "tool_node",
        "end": END
    }
)

workflow.add_edge("tool_node", "agent_node")

graph = workflow.compile()


## Agent Execucation Function

def run_agent(question: str)->dict:
    initial_state = {
        "messages": [{"role": "user","content": question}],
        "available_tools": tool_descriptions,
    }
    result=graph.invoke(initial_state)
    return result




def rag_agent_wapper(question):
    qdrant_client = QdrantClient(url="http://qdrant:6333")

    result = run_agent(question)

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
        "answer": result.get("answer",""),
        "used_context": used_context,
    }
