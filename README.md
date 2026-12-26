# Agentic RAG shopping assistant

A shopping assistant built during the End-to-End AI Engineering Bootcamp. The Streamlit client sends questions to FastAPI. A LangGraph agent routes shopping requests, calls the catalog search tool, and returns product references.

## How search works

1. Qdrant retrieves up to 50 candidates each from BGE-M3 dense vectors and BM25 sparse vectors.
2. Weighted reciprocal rank fusion combines the rankings with a 3:1 dense-to-sparse weight.
3. Cohere reranks 30 candidates and returns five by default. The agent can issue additional searches.

## Local setup

Install Docker Desktop with Compose and start the engine. Run these PowerShell commands at the repository root.

~~~powershell
Copy-Item .env.example .env
docker volume create omniroute-data
~~~

Fill in the local environment file before starting the services. Configure OmniRoute for Cloudflare GLM-4.7 Flash. Provide Cloudflare credentials for embeddings and a Cohere key for reranking. Keep the other required settings present. LangSmith tracing is optional. Model calls may incur charges.

~~~powershell
docker compose up -d --build
docker compose ps
~~~

Open [Streamlit](http://localhost:8851) or [FastAPI docs](http://localhost:8000/docs). Keep these development services on a trusted network.

**Catalog prerequisite** — A fresh checkout starts without product data. Restore or populate the Qdrant collection named Amazon-items-collection-01-hybrid-search with named vectors embedding (1,024-dimensional BGE-M3) and bm25 (sparse). Payloads use parent_asin, description, average_rating, image and price. The repository excludes database storage, raw data, credentials and generated results.

## Retrieval evaluation

The local benchmark used 1,000 products and 170 synthetic questions, including 20 negative cases. The table reports macro averages on 150 positive queries. Many questions use product title fragments, so the results describe catalog lookup under these conditions.

| Retriever | Recall@5 | MRR@5 | NDCG@5 |
| --- | ---: | ---: | ---: |
| Dense | 95.33% | 0.959 | 0.945 |
| BM25 | 95.17% | 0.926 | 0.921 |
| Weighted fusion | 96.50% | 0.957 | 0.950 |
| Fusion + Cohere | 98.17% | 0.971 | 0.972 |

The agent reached 91.89% Recall@5 using the first five unique results across its searches. Retrieval scores do not measure factual accuracy. The search tool currently omits prices from the text shown to the model.

To generate cases and run a local BM25 check against a populated 1,000-product collection, use Python from the app directory.

~~~powershell
Set-Location app
python -m api.evals.catalog_cases
python -m api.evals.ablation bm25 --retrieval-only --out api/evals/results/first-run
~~~

Use a new output directory for each run. Full model evaluations require additional provider configuration. The optional judge uses RAGAS and langchain-openai. The resume utility expects prior local result files. The legacy shopping tests target an earlier graph interface.
