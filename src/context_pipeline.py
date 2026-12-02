"""Сборка context pipeline для L1-поддержки Метрики."""

from __future__ import annotations

import os
from dataclasses import dataclass

import tiktoken
from openai import OpenAI

COMPONENT_ORDER = (
    "system_instructions",
    "memory_retrieval",
    "tool_results",
    "conversation_history",
)

PRICE_PER_1K_RUB = 0.1
_ENCODING = tiktoken.get_encoding("o200k_harmony")


@dataclass
class ContextBudget:
    """Лимиты токенов по компонентам + резерв на generation."""

    system_instructions: int = 400
    memory_retrieval: int = 1200
    tool_results: int = 800
    conversation_history: int = 1200
    generation_space: int = 500

    @property
    def total_input_limit(self) -> int:
        return (
            self.system_instructions
            + self.memory_retrieval
            + self.tool_results
            + self.conversation_history
        )

    @property
    def window(self) -> int:
        return self.total_input_limit + self.generation_space


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_ENCODING.encode(text))


def clip(text: str, max_tokens: int) -> str:
    if count_tokens(text) <= max_tokens:
        return text
    lo, hi = 0, len(text)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid].rstrip() + ("…" if mid < len(text) else "")
        if count_tokens(candidate) <= max_tokens:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best or "…"


def build_context(
    *,
    system_instructions: str,
    memory_retrieval: str,
    tool_results: str,
    conversation_history: str,
    budget: ContextBudget | None = None,
) -> dict[str, str]:
    budget = budget or ContextBudget()
    parts = {
        "system_instructions": clip(system_instructions, budget.system_instructions),
        "memory_retrieval": clip(memory_retrieval, budget.memory_retrieval),
        "tool_results": clip(tool_results, budget.tool_results),
        "conversation_history": clip(conversation_history, budget.conversation_history),
    }
    return {key: parts[key] for key in COMPONENT_ORDER}


def render_messages(
    context: dict[str, str], user_question: str
) -> list[dict[str, str]]:
    system_body = "\n\n".join(
        f"## {key}\n{context[key]}" for key in COMPONENT_ORDER if context.get(key)
    )
    return [
        {"role": "system", "content": system_body},
        {"role": "user", "content": user_question},
    ]


def inspect_context(context: dict[str, str]) -> dict:
    per = {k: count_tokens(v) for k, v in context.items()}
    total = sum(per.values())
    heaviest = max(per, key=per.get) if per else None
    return {
        "per_component_tokens": per,
        "total_input_tokens": total,
        "heaviest_component": heaviest,
        "order": list(context.keys()),
    }


def trim_to_budget(context: dict[str, str], budget: ContextBudget) -> dict[str, str]:
    current = dict(context)
    priority = ["conversation_history", "memory_retrieval", "tool_results"]
    while inspect_context(current)["total_input_tokens"] > budget.total_input_limit:
        trimmed = False
        for key in priority:
            if count_tokens(current.get(key, "")) <= 50:
                continue
            text = current[key]
            new_len = max(40, int(len(text) * 0.8))
            current[key] = clip(text[:new_len], max(50, count_tokens(text) * 4 // 5))
            trimmed = True
            break
        if not trimmed:
            break
    return {k: current[k] for k in COMPONENT_ORDER}


def estimate_cost_rub(prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens / 1000) * PRICE_PER_1K_RUB + (
        completion_tokens / 1000
    ) * PRICE_PER_1K_RUB


def ask_with_context(
    context: dict[str, str], user_question: str, *, max_tokens: int = 1500
) -> dict:
    api_key = os.getenv("LLM_API_KEY", "")
    base_url = os.getenv("LLM_BASE_URL", "https://llm.api.cloud.yandex.net/v1")
    model = os.getenv("LLM_MODEL", "")
    if not api_key or not model or "ваш_" in api_key:
        raise RuntimeError("Задайте LLM_API_KEY и LLM_MODEL (gpt-oss-20b в AI Studio)")

    messages = render_messages(context, user_question)
    estimated_prompt = sum(count_tokens(m["content"]) for m in messages)

    client = OpenAI(api_key=api_key, base_url=base_url)
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0,
    )
    usage = resp.usage
    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0
    content = resp.choices[0].message.content or ""
    return {
        "answer": content,
        "estimated_content_tokens": estimated_prompt,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "cost_rub": round(estimate_cost_rub(prompt_tokens, completion_tokens), 4),
        "messages": messages,
    }
