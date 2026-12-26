from dotenv import load_dotenv
import os

from app.agents.retrieval_generation import rag_pipeline

load_dotenv()
from huggingface_hub import InferenceClient

client = InferenceClient(
    provider="hf-inference",
    api_key=os.environ["HF_TOKEN"],
)

from qdrant_client import QdrantClient
from langsmith import Client
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings

from ragas.dataset_schema import SingleTurnSample
from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall, Faithfulness, ResponseRelevancy
from langchain_huggingface import HuggingFaceEndpointEmbeddings

ls_client = Client()
qdrant_client = QdrantClient(
    url="http://qdrant:6333"
)

ragas_llm=LangchainLLMWrapper(
    ChatOpenAI(
        model_name="kr/claude-sonnet-4.5",
        base_url="http://omniroute:20128/v1",
        api_key=os.environ["OMNI_API_KEY"],
    )
)
from langchain_huggingface import HuggingFaceEndpointEmbeddings

ragas_embeddings = LangchainEmbeddingsWrapper(
    HuggingFaceEndpointEmbeddings(
        model="BAAI/bge-m3",
        huggingfacehub_api_token=os.environ["HF_TOKEN"],
    )
)

async def ragas_faithfulness(run, example):
    sample = SingleTurnSample(
        user_input=run.inputs["question"],
        response=run.outputs["answer"],
        retrieved_contexts=run.outputs["retrived_context"],
    )
    scorer=Faithfulness(llm=ragas_llm)

    return await scorer.single_turn_ascore(sample)

async def ragas_response_relevancy(run, example):

    sample = SingleTurnSample(
        user_input=run.inputs["question"],
        response=run.outputs["answer"],
        retrieved_contexts=run.outputs["retrived_context"]
    )
    scorer = ResponseRelevancy(llm=ragas_llm, embeddings=ragas_embeddings)

    return await scorer.single_turn_ascore(sample)


async def ragas_context_precision_id_based(run, example):

    sample = SingleTurnSample(
        retrieved_context_ids=run.outputs["retrived_context_ids"],
        reference_context_ids=example.outputs["reference_context_ids"]
    )
    scorer = IDBasedContextPrecision()

    return await scorer.single_turn_ascore(sample)

async def ragas_context_recall_id_based(run, example):

    sample = SingleTurnSample(
        retrieved_context_ids=run.outputs["retrived_context_ids"],
        reference_context_ids=example.outputs["reference_context_ids"]
    )
    scorer = IDBasedContextRecall()

    return await scorer.single_turn_ascore(sample)


results = ls_client.evaluate(
    lambda x: rag_pipeline(x["question"],qdrant_client, top_k=5),
    data="rag-evaluation-dataset",
    evaluators=[
        ragas_faithfulness,
        ragas_response_relevancy,
        ragas_context_precision_id_based,
        ragas_context_recall_id_based
    ],
    experiment_prefix="retrieve",
    max_concurrency=1
)