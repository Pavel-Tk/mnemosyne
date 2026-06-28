"""LLM access (OpenRouter) + prompt templates.

The LLM's only jobs are bounded, robust tasks: extract + classify evidence
(ingest) and explain an already-computed status (recall). It never emits scores.
"""

from service.llm.openrouter import LLM, LLMError  # noqa: F401
