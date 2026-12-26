"""Optional RAGAS scoring using the same models as the week 1 notebook."""
import math
import os
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.dataset_schema import SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, ResponseRelevancy


async def score(row):
    llm = LangchainLLMWrapper(ChatOpenAI(
        model="cf/@cf/zai-org/glm-4.7-flash", temperature=0,
        base_url=os.environ["OMNI_BASE_URL"], api_key=os.environ["OMNI_API_KEY"]))
    embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(
        model="@cf/baai/bge-m3", check_embedding_ctx_length=False,
        base_url=f"https://api.cloudflare.com/client/v4/accounts/{os.environ['CLOUDFLARE_ACCOUNT_ID']}/ai/v1",
        api_key=os.environ["CLOUDFLARE_API_KEY"]))
    sample = SingleTurnSample(user_input=row["question"], response=row["answer"],
                              retrieved_contexts=row["contexts"])
    result = {}
    for key, metric in [
        ("faithfulness", Faithfulness(llm=llm)),
        ("answer_relevancy", ResponseRelevancy(llm=llm, embeddings=embeddings, strictness=3)),
    ]:
        try:
            value = float(await metric.single_turn_ascore(sample))
            result[key] = value if math.isfinite(value) else None
        except Exception as exc:
            result[key + "_error"] = type(exc).__name__
    return result
