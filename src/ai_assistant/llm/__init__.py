"""LLM package: resilient google-genai router and spoken-word prompts."""

from ai_assistant.llm.prompts import build_system_prompt, format_contents
from ai_assistant.llm.router import GenAIRouter, ModelTelemetry

__all__ = ["GenAIRouter", "ModelTelemetry", "build_system_prompt", "format_contents"]


if __name__ == "__main__":
    print("llm package exports:", __all__)
