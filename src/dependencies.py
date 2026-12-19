from functools import lru_cache
from typing import Annotated, Generator

from fastapi import Depends, Request
from sqlalchemy.orm import Session
from src.config import Settings
from src.db.interfaces.base import BaseDatabase
from src.services.arxiv.client import ArxivClient
from src.services.opensearch.client import OpenSearchClient
from src.services.pdf_parser.parser import PDFParserService
## embedding part
#from src.services.embeddings.jina_client import JinaEmbeddingsClient

## why does this file exist?
## This file defines the dependencies for the application, such as database connections, clients for external services, and application
#  settings. 
## It provides a centralized place to manage these dependencies and makes it easy to inject them into FastAPI routes and other parts of
#  the application using the Depends mechanism. 
## By using dependency injection, we can keep our code modular and testable, as we can easily swap out implementations of these 
# dependencies for testing or different environments.


from functools import lru_cache
from typing import Annotated, Generator

from fastapi import Depends, Request
from sqlalchemy.orm import Session
from src.config import Settings
from src.db.interfaces.base import BaseDatabase
from src.services.arxiv.client import ArxivClient
from src.services.embeddings.jina_client import JinaEmbeddingsClient
from src.services.opensearch.client import OpenSearchClient
from src.services.pdf_parser.parser import PDFParserService
from src.services.LLM.client import BedrockClient
from src.services.cache.client import CacheClient
from src.services.langfuse.client import LangfuseTracer
from src.services.langfuse.judge import OnlineJudge
from src.services.agents.agentic_rag import AgenticRAGService
## from src.services.LLM.client_ollama import OllamaClient ## ollama


@lru_cache
def get_settings() -> Settings:
    """Get application settings."""
    return Settings()


def get_request_settings(request: Request) -> Settings:
    """Get settings from the request state."""
    return request.app.state.settings


def get_database(request: Request) -> BaseDatabase:
    """Get database from the request state."""
    return request.app.state.database


def get_db_session(database: Annotated[BaseDatabase, Depends(get_database)]) -> Generator[Session, None, None]:
    """Get database session dependency."""
    with database.get_session() as session:
        yield session


def get_opensearch_client(request: Request) -> OpenSearchClient:
    """Get OpenSearch client from the request state."""
    return request.app.state.opensearch_client


def get_arxiv_client(request: Request) -> ArxivClient:
    """Get arXiv client from the request state."""
    return request.app.state.arxiv_client


def get_pdf_parser(request: Request) -> PDFParserService:
    """Get PDF parser service from the request state."""
    return request.app.state.pdf_parser


def get_embeddings_service(request: Request) -> JinaEmbeddingsClient:
    """Get embeddings service from the request state."""
    return request.app.state.embeddings_service


def get_bedrock_client(request: Request) -> BedrockClient:
    """Get Bedrock LLM client from the request state."""
    return request.app.state.bedrock_client


def get_langfuse_tracer(request: Request) -> LangfuseTracer:
    """Get Langfuse tracer from the request state."""
    return request.app.state.langfuse_tracer


def get_online_judge(request: Request) -> OnlineJudge:
    """Get the background LLM-as-judge from the request state."""
    return request.app.state.online_judge


def get_cache_client(request: Request) -> CacheClient | None:
    """Get cache client from the request state (None if Redis is unavailable)."""
    return getattr(request.app.state, "cache_client", None)


def get_agentic_rag_service(request: Request) -> AgenticRAGService:
    """Get the agentic RAG (LangGraph) service from the request state."""
    return request.app.state.agentic_rag_service


## ollama
#def get_ollama_client(request: Request) -> OllamaClient:
#    """Get Ollama client from the request state."""
#    return request.app.state.ollama_client


# Dependency annotations
SettingsDep = Annotated[Settings, Depends(get_settings)]
DatabaseDep = Annotated[BaseDatabase, Depends(get_database)]
SessionDep = Annotated[Session, Depends(get_db_session)]
OpenSearchDep = Annotated[OpenSearchClient, Depends(get_opensearch_client)]
ArxivDep = Annotated[ArxivClient, Depends(get_arxiv_client)]
PDFParserDep = Annotated[PDFParserService, Depends(get_pdf_parser)]
EmbeddingsDep = Annotated[JinaEmbeddingsClient, Depends(get_embeddings_service)]
BedrockDep = Annotated[BedrockClient, Depends(get_bedrock_client)]
LangfuseDep = Annotated[LangfuseTracer, Depends(get_langfuse_tracer)]
CacheDep = Annotated[CacheClient | None, Depends(get_cache_client)]
JudgeDep = Annotated[OnlineJudge, Depends(get_online_judge)]
AgenticRAGDep = Annotated[AgenticRAGService, Depends(get_agentic_rag_service)]
#OllamaDep = Annotated[OllamaClient, Depends(get_ollama_client)]  ## ollama