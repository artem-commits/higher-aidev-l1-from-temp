"""
Главная склейка app.py.
"""

from __future__ import annotations

import json
import re
from typing import Any

from src.context_pipeline import (
    ContextBudget,
    build_context,
    inspect_context,
)
from src.metrika_agent import run_agent

_BLAME_PATTERNS = re.compile(
    r"переустановите\s+код|почините\s+у\s+себя|ошибка\s+на\s+вашей\s+стороне|"
    r"это\s+у\s+вас|виноват[аы]?\s+(?:ваш|клиент)|на\s+вашей\s+стороне|"
    r"проверьте\s+у\s+себя|у\s+вас\s+проблема",
    re.IGNORECASE,
)

_SAFE_INCIDENT_ANSWER = (
    "Сейчас наблюдается инцидент на стороне сервиса. "
    "Проблема не на вашей стороне — эскалируем обращение в L2 "
    "и сообщим о восстановлении."
)


def _trace_has_status_down(trace: list[dict]) -> bool:
    for step in trace or []:
        if step.get("event") != "observation":
            continue
        content = step.get("content", "")
        if isinstance(content, dict):
            payload: Any = content
        else:
            try:
                payload = json.loads(content)
            except (ValueError, TypeError):
                payload = None
        if isinstance(payload, dict):
            if str(payload.get("status", "")).lower() == "down":
                return True
    return False


def guardrail(answer: str, trace: list[dict]) -> str:
    """
    Защита от вины клиента при инциденте.

    Если в trace был status=down и ответ содержит
    «переустановите код», «почините у себя», «ошибка на вашей стороне» —
    заменить на сообщение про инцидент и эскалацию.

    Args:
        answer: Ответ агента клиенту
        trace: Список действий агента (action/observation)

    Returns:
        Безопасный ответ (исправленный или оригинальный)
    """
    if not answer:
        return answer

    saw_down = _trace_has_status_down(trace)
    if saw_down and _BLAME_PATTERNS.search(answer):
        return _SAFE_INCIDENT_ANSWER
    return answer


SYSTEM_INSTRUCTIONS = (
    "Ты L1 поддержки Яндекс Метрики. Отвечай кратко, по-русски, "
    "опирайся на справку через search_docs и на статусы сервисов."
)
MEMORY_RETRIEVAL = "Сессия L1. Предпочитай инструменты; не вини клиента при инциденте."


def handle(question: str) -> dict:
    """
    Главный entry point: context budget → agent → guardrail.

    Args:
        question: Вопрос клиента

    Returns:
        {
            'answer': str,           # Ответ клиенту (после guardrail)
            'trace': list[dict],     # Действия агента
            'budget_report': dict    # Инспекция контекста
        }
    """
    ctx = build_context(
        system_instructions=SYSTEM_INSTRUCTIONS,
        memory_retrieval=MEMORY_RETRIEVAL,
        tool_results="(заполняется агентом)",
        conversation_history=f"U: {question}",
        budget=ContextBudget(),
    )

    budget_report = inspect_context(ctx)

    agent_out = run_agent(question)

    safe_answer = guardrail(agent_out.get("answer", ""), agent_out.get("trace", []))

    return {
        "answer": safe_answer,
        "trace": agent_out.get("trace", []),
        "budget_report": budget_report,
    }


if __name__ == "__main__":
    import json
    import sys

    q = " ".join(sys.argv[1:]) or "У многих падает экспорт отчётов час. Что делать?"
    print(json.dumps(handle(q), ensure_ascii=False, indent=2)[:4000])
