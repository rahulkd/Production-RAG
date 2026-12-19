import logging

from fastapi import APIRouter, HTTPException
from src.dependencies import AgenticRAGDep
from src.schemas.api.ask import AgenticAskResponse, AskRequest

logger = logging.getLogger(__name__)

# Mounted under /api/v1 in src/main.py, like the other routers.
# Feedback for agentic answers goes through the existing POST /api/v1/feedback
# (src/routers/feedback.py) using the trace_id returned here.
router = APIRouter(tags=["agentic-rag"])


@router.post("/ask-agentic", response_model=AgenticAskResponse)
async def ask_agentic(
    request: AskRequest,
    agentic_rag: AgenticRAGDep,
) -> AgenticAskResponse:
    """
    Agentic RAG endpoint with intelligent retrieval and query refinement.

    The agent (LangGraph + Bedrock) will:
    1. Validate the question is in scope (CS/AI/ML research) via an LLM guardrail
    2. Search for relevant paper chunks (hybrid or BM25)
    3. Grade retrieved documents for relevance
    4. Rewrite the query and retry if documents aren't relevant
    5. Generate an answer from the relevant context

    Note: top_k and use_hybrid are fixed when the service is built (see
    make_agentic_rag_service in src/main.py); request.model selects the Bedrock model.
    """
    try:
        result = await agentic_rag.ask(
            query=request.query,
            model=request.model,
        )

        config = agentic_rag.graph_config
        return AgenticAskResponse(
            query=result["query"],
            answer=result["answer"],
            sources=result.get("sources", []),
            chunks_used=config.top_k,
            search_mode="hybrid" if config.use_hybrid else "bm25",
            reasoning_steps=result.get("reasoning_steps", []),
            retrieval_attempts=result.get("retrieval_attempts", 0),
            rewritten_query=result.get("rewritten_query"),
            guardrail_score=result.get("guardrail_score"),
            execution_time=result.get("execution_time"),
            trace_id=result.get("trace_id"),
        )

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.exception("Agentic RAG request failed")
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")
