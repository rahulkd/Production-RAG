import json
import logging
import re
from typing import Any, Dict, List, Optional, Type

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel

from src.config import get_settings
from src.services.langfuse.tracer import bedrock_usage

from ..models import ReasoningStep, SourceItem, ToolArtefact

logger = logging.getLogger(__name__)

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def _usage_to_converse(usage_metadata: Optional[Dict[str, Any]]) -> Optional[Dict[str, int]]:
    """Map LangChain ``usage_metadata`` onto Bedrock Converse ``usage`` keys for bedrock_usage()."""
    if not usage_metadata:
        return None
    return {
        "inputTokens": usage_metadata.get("input_tokens", 0),
        "outputTokens": usage_metadata.get("output_tokens", 0),
        "totalTokens": usage_metadata.get("total_tokens", 0),
    }


def _parse_from_text(schema: Type[BaseModel], raw: Any) -> Optional[BaseModel]:
    """Fallback for models without forced tool calling (Llama on Bedrock Converse):
    when the model answers in text instead of calling the schema tool, pull the
    first JSON object out of the reply and validate it against the schema."""
    content = getattr(raw, "content", raw)
    if isinstance(content, list):  # Converse content blocks
        content = "".join(b.get("text", "") for b in content if isinstance(b, dict))
    match = _JSON_OBJECT.search(content or "")
    if not match:
        return None
    try:
        return schema.model_validate(json.loads(match.group(0)))
    except Exception:
        return None


async def ainvoke_llm(
    runtime,
    name: str,
    prompt: str,
    temperature: float,
    schema: Optional[Type[BaseModel]] = None,
    parent=None,
):
    """Invoke the Bedrock chat model from the runtime context, traced in Langfuse (v2 SDK).

    Replaces the Langfuse v3 LangChain CallbackHandler: each LLM call is recorded as a
    Langfuse generation (nested under ``parent`` span, else the request trace) with
    token usage and cost, matching how /ask reports Bedrock usage.

    :param runtime: LangGraph Runtime[Context]
    :param name: Generation name shown in Langfuse
    :param prompt: Prompt text
    :param temperature: Sampling temperature
    :param schema: Optional pydantic model for structured output
    :param parent: Optional Langfuse span to nest the generation under
    :returns: Parsed schema instance when ``schema`` is given, else the AIMessage
    :raises ValueError: If structured output could not be parsed
    """
    ctx = runtime.context
    llm = ctx.llm_client.get_langchain_model(model=ctx.model_name, temperature=temperature)

    generation = None
    observer = parent or ctx.trace
    if ctx.langfuse_enabled and observer is not None:
        try:
            generation = observer.generation(
                name=name,
                model=ctx.model_name,
                input={"prompt": prompt},
                model_parameters={"temperature": temperature},
                metadata={"structured_output": schema.__name__ if schema else None},
            )
        except Exception as e:
            logger.warning(f"Failed to create Langfuse generation {name}: {e}")

    try:
        if schema is None:
            raw = await llm.ainvoke(prompt)
            result = raw
            output = raw.content
        else:
            response = await llm.with_structured_output(schema, include_raw=True).ainvoke(prompt)
            raw = response["raw"]
            result = response.get("parsed") or _parse_from_text(schema, raw)
            if result is None:
                raise ValueError(f"LLM did not return valid {schema.__name__} output")
            output = result.model_dump()
    except Exception as e:
        if generation:
            try:
                generation.end(level="ERROR", status_message=str(e))
            except Exception:
                pass
        raise

    if generation:
        prices = get_settings().bedrock
        try:
            generation.end(
                output=output,
                usage=bedrock_usage(
                    _usage_to_converse(getattr(raw, "usage_metadata", None)),
                    prices.input_price_per_1m_tokens,
                    prices.output_price_per_1m_tokens,
                ),
            )
        except Exception as e:
            logger.warning(f"Failed to end Langfuse generation {name}: {e}")

    return result


def extract_sources_from_tool_messages(messages: List) -> List[SourceItem]:
    """Extract sources from tool messages in conversation.

    :param messages: List of messages from graph state
    :returns: List of SourceItem objects
    """
    sources = []

    for msg in messages:
        if isinstance(msg, ToolMessage) and hasattr(msg, "name"):
            if msg.name == "retrieve_papers":
                # Parse tool response for sources
                # This would need to parse the actual document metadata
                # For now, return empty list
                pass

    return sources


def extract_tool_artefacts(messages: List) -> List[ToolArtefact]:
    """Extract tool artifacts from messages.

    :param messages: List of messages from graph state
    :returns: List of ToolArtefact objects
    """
    artefacts = []

    for msg in messages:
        if isinstance(msg, ToolMessage):
            artefact = ToolArtefact(
                tool_name=getattr(msg, "name", "unknown"),
                tool_call_id=getattr(msg, "tool_call_id", ""),
                content=msg.content,
                metadata={},
            )
            artefacts.append(artefact)

    return artefacts


def create_reasoning_step(
    step_name: str,
    description: str,
    metadata: Optional[Dict] = None,
) -> ReasoningStep:
    """Create a reasoning step record.

    :param step_name: Name of the step/node
    :param description: Human-readable description
    :param metadata: Additional metadata
    :returns: ReasoningStep object
    """
    return ReasoningStep(
        step_name=step_name,
        description=description,
        metadata=metadata or {},
    )


def filter_messages(messages: List) -> List[AIMessage | HumanMessage]:
    """Filter messages to include only HumanMessage and AIMessage types.

    Excludes tool messages and other internal message types.

    :param messages: List of messages to filter
    :returns: Filtered list of messages
    """
    return [msg for msg in messages if isinstance(msg, (HumanMessage, AIMessage))]


def get_latest_query(messages: List) -> str:
    """Get the latest user query from messages.

    :param messages: List of messages
    :returns: Latest query text
    :raises ValueError: If no user query found
    """
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return msg.content

    raise ValueError("No user query found in messages")


def get_latest_context(messages: List) -> str:
    """Get the latest context from tool messages.

    :param messages: List of messages
    :returns: Latest context text or empty string
    """
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage):
            return msg.content if hasattr(msg, "content") else ""

    return ""
