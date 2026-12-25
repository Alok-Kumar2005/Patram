"""LiteLLM Router setup for agent LLMs with Groq primary and Gemini fallback."""

from __future__ import annotations

from typing import Any

from langchain_litellm import ChatLiteLLMRouter
from litellm import Router

from backend.app.core.settings import Settings, get_settings
from backend.app.core.logging import get_logger

logger = get_logger(__name__)


def create_litellm_router(settings: Settings | None = None) -> Router:
    """Create a LiteLLM Router with Groq primary and Gemini fallback.
    
    Returns:
        Router: LiteLLM Router configured with retries and cooldowns.
    """
    cfg = settings or get_settings()
    
    if not cfg.primary_llm:
        raise ValueError("PRIMARY_LLM environment variable is required")
    
    # Build model list with primary and fallbacks
    model_list = [
        {
            "model_name": "agent-llm",
            "litellm_params": {
                "model": cfg.primary_llm,
                "api_key": cfg.groq_api_key if "groq" in cfg.primary_llm.lower() else cfg.gemini_api_key,
            },
        }
    ]
    
    # Add fallback models
    for idx, fallback_model in enumerate(cfg.fallback_llms):
        model_list.append({
            "model_name": "agent-llm",
            "litellm_params": {
                "model": fallback_model,
                "api_key": cfg.gemini_api_key if "gemini" in fallback_model.lower() else cfg.groq_api_key,
            },
        })
    
    logger.info(
        "creating_litellm_router",
        primary_llm=cfg.primary_llm,
        fallback_count=len(cfg.fallback_llms),
    )
    
    # Create router with retries and cooldowns
    router = Router(
        model_list=model_list,
        retry_after=5,  # Retry after 5 seconds on rate limit
        num_retries=3,  # Retry up to 3 times
        timeout=cfg.llm_timeout_seconds,
        fallbacks=[{"agent-llm": cfg.fallback_llms}] if cfg.fallback_llms else [],
        set_verbose=False,
    )
    
    return router


def create_agent_model(settings: Settings | None = None) -> ChatLiteLLMRouter:
    """Create ChatLiteLLMRouter for agent with tool calling support.
    
    Returns:
        ChatLiteLLMRouter: LangChain chat model using LiteLLM Router.
    """
    cfg = settings or get_settings()
    router = create_litellm_router(cfg)
    
    return ChatLiteLLMRouter(
        router=router,
        model="agent-llm",
        temperature=0.0,
        streaming=True,
    )


def create_judge_model(settings: Settings | None = None) -> ChatLiteLLMRouter:
    """Create ChatLiteLLMRouter for answer evaluation.
    
    Returns:
        ChatLiteLLMRouter: LangChain chat model for structured output.
    """
    cfg = settings or get_settings()
    
    if not cfg.judge_llm:
        raise ValueError("JUDGE_LLM environment variable is required")
    
    # Create a separate router for judge with single model
    model_list = [
        {
            "model_name": "judge-llm",
            "litellm_params": {
                "model": cfg.judge_llm,
                "api_key": cfg.gemini_api_key if "gemini" in cfg.judge_llm.lower() else cfg.groq_api_key,
            },
        }
    ]
    
    router = Router(
        model_list=model_list,
        num_retries=3,
        timeout=cfg.llm_timeout_seconds,
        set_verbose=False,
    )
    
    return ChatLiteLLMRouter(
        router=router,
        model="judge-llm",
        temperature=0.0,
        streaming=False,
    )


def create_summarization_model(settings: Settings | None = None) -> ChatLiteLLMRouter:
    """Create a cheap model for summarization through the Router.
    
    Returns:
        ChatLiteLLMRouter: Configured for fast, cheap summarization.
    """
    cfg = settings or get_settings()
    
    # Use primary LLM for summarization (could be configured separately)
    if not cfg.primary_llm:
        raise ValueError("PRIMARY_LLM environment variable is required")
    
    model_list = [
        {
            "model_name": "summary-llm",
            "litellm_params": {
                "model": cfg.primary_llm,
                "api_key": cfg.groq_api_key if "groq" in cfg.primary_llm.lower() else cfg.gemini_api_key,
            },
        }
    ]
    
    router = Router(
        model_list=model_list,
        num_retries=2,
        timeout=30.0,
        set_verbose=False,
    )
    
    return ChatLiteLLMRouter(
        router=router,
        model="summary-llm",
        temperature=0.0,
        streaming=False,
    )
