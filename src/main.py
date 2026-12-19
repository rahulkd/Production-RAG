import logging
import os
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from src.config import get_settings
from src.db.factory import make_database
from src.routers import agentic_ask, feedback, hybrid_search, ping
from src.routers.ask import ask_router, stream_router
from src.services.agents.factory import make_agentic_rag_service
from src.services.arxiv.factory import make_arxiv_client
from src.services.cache.factory import make_cache_client
from src.services.embeddings.factory import make_embeddings_service
from src.services.langfuse.factory import make_langfuse_tracer
from src.services.langfuse.judge import OnlineJudge
from src.services.LLM.factory import make_bedrock_client
from src.services.opensearch.factory import make_search_client
from src.services.pdf_parser.factory import make_pdf_parser_service

#from src.services.LLM.factory import make_ollama_client  ## ollama

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan for the API.
    """
    logger.info("Starting RAG API...")

    settings = get_settings()
    app.state.settings = settings

    database = make_database()
    app.state.database = database
    logger.info("Database connected")

    # Initialize search service
    opensearch_client = make_search_client()
    app.state.opensearch_client = opensearch_client
    logger.info(f"Search index: {opensearch_client.index_name} (OPENSEARCH__ACTIVE_INDEX={settings.opensearch.active_index})")

    # Verify OpenSearch connectivity and create index if needed
    if opensearch_client.health_check():
        logger.info("OpenSearch connected successfully")

        # The evaluation corpus is built once and then frozen; creating it empty
        # here would make the API answer "no relevant information" for everything.
        if settings.opensearch.active_index == "evaluation" and not opensearch_client.client.indices.exists(index=opensearch_client.index_name):
            raise RuntimeError(
                f"OPENSEARCH__ACTIVE_INDEX=evaluation but index {opensearch_client.index_name!r} does not exist. "
                "Build it with `python -m src.evaluation.corpus.build`, or set OPENSEARCH__ACTIVE_INDEX=production."
            )

        # Setup hybrid index (supports all search types)
        setup_results = opensearch_client.setup_indices(force=False)
        if setup_results.get("hybrid_index"):
            logger.info("Hybrid index created")
        else:
            logger.info("Hybrid index already exists")

        # Get simple statistics
        try:
            stats = opensearch_client.client.count(index=opensearch_client.index_name)
            logger.info(f"OpenSearch ready: {stats['count']} documents indexed")
        except Exception:
            logger.info("OpenSearch index ready (stats unavailable)")
    else:
        logger.warning("OpenSearch connection failed - search features will be limited")

    # Initialize other services (kept for future endpoints and notebook demos)
    app.state.arxiv_client = make_arxiv_client()
    app.state.pdf_parser = make_pdf_parser_service()
    app.state.embeddings_service = make_embeddings_service()
    app.state.bedrock_client = make_bedrock_client()
    #app.state.ollama_client = make_ollama_client()  ## ollama
    app.state.langfuse_tracer = make_langfuse_tracer()
    app.state.online_judge = OnlineJudge(app.state.bedrock_client, app.state.langfuse_tracer, settings)
    # The cache is optional: if Redis is unreachable, serve requests uncached
    # rather than failing startup.
    try:
        app.state.cache_client = make_cache_client(settings)
    except Exception as e:
        logger.warning(f"Redis cache unavailable, continuing without cache: {e}")
        app.state.cache_client = None
    # Agentic RAG (LangGraph) over the same OpenSearch / Jina / Bedrock / Langfuse clients
    app.state.agentic_rag_service = make_agentic_rag_service(
        opensearch_client=opensearch_client,
        llm_client=app.state.bedrock_client,
        embeddings_client=app.state.embeddings_service,
        langfuse_tracer=app.state.langfuse_tracer,
    )
    logger.info("Services initialized: arXiv API client, PDF parser, OpenSearch, Embeddings, Bedrock LLM, Langfuse, Cache, Agentic RAG")

    logger.info("API ready")
    yield

    # Cleanup
    await app.state.online_judge.aclose()  # let pending judgments send their scores
    app.state.langfuse_tracer.shutdown()  # flush buffered traces
    database.teardown()
    logger.info("API shutdown complete")


app = FastAPI(
    title="arXiv Paper Curator API",
    description="Personal arXiv CS.AI paper curator with RAG capabilities",
    version=os.getenv("APP_VERSION", "0.1.0"),
    lifespan=lifespan,
)

# Include routers
app.include_router(ping.router, prefix="/api/v1")  # Health check endpoint
app.include_router(hybrid_search.router, prefix="/api/v1")  # Search chunks with BM25/hybrid
app.include_router(ask_router, prefix="/api/v1")  # RAG question answering with LLM
app.include_router(stream_router, prefix="/api/v1")  # Streaming RAG responses
app.include_router(feedback.router, prefix="/api/v1")  # User feedback -> Langfuse scores
app.include_router(agentic_ask.router, prefix="/api/v1")  # Agentic RAG (LangGraph + Bedrock)


if __name__ == "__main__":
    uvicorn.run(app, port=8000, host="0.0.0.0")
