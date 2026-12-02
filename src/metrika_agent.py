"""Агент L1-поддержки Яндекс Метрики: 4 tools на LangGraph ReAct."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Literal

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from src.rag_pipeline import MetrikaRAG, RagConfig

DOCS_DIR = Path(os.getenv("METRIKA_DOCS_PATH", "data/docs"))

TICKETS: list[dict[str, Any]] = [
    {
        "id": "TICK-1001",
        "title": "Нет данных в отчётах после установки счётчика",
        "status": "open",
        "component": "collection",
        "summary": "Клиент установил код вчера, отчёты пустые.",
    },
    {
        "id": "TICK-1002",
        "title": "Вебвизор не записывает визиты",
        "status": "open",
        "component": "webvisor",
        "summary": "Несколько клиентов за час: вебвизор пустой.",
    },
    {
        "id": "TICK-1003",
        "title": "Цели не срабатывают на кнопку",
        "status": "resolved",
        "component": "goals",
        "summary": "Решено: неверный селектор CSS. Проверка _ym_debug=2.",
    },
    {
        "id": "TICK-1004",
        "title": "Расхождение с Директом по конверсиям",
        "status": "open",
        "component": "reports",
        "summary": "Разная атрибуция и окна конверсии.",
    },
    {
        "id": "TICK-1005",
        "title": "Экспорт отчёта падает по таймауту",
        "status": "open",
        "component": "export",
        "summary": "Массовые жалобы на экспорт за последний час.",
    },
]

COMPONENTS: dict[str, dict[str, str]] = {
    "collection": {"status": "operational", "detail": "Сбор хитов штатно."},
    "webvisor": {
        "status": "degraded",
        "detail": "Пустые записи Вебвизора в части регионов.",
    },
    "goals": {"status": "operational", "detail": "Цели в норме."},
    "reports": {"status": "operational", "detail": "Отчёты штатно."},
    "export": {"status": "down", "detail": "Экспорт недоступен: инцидент."},
    "api": {"status": "operational", "detail": "API в пределах SLO."},
}

_CREATED: list[dict[str, Any]] = []
_RAG: MetrikaRAG | None = None


def _get_rag() -> MetrikaRAG:
    global _RAG
    if _RAG is None:
        _RAG = MetrikaRAG.index_docs(DOCS_DIR, RagConfig(top_k=3))
    return _RAG


@tool
def search_docs(query: str, top_k: int = 3) -> str:
    """
    Ищет в справке Метрики (snapshot).

    Когда вызывать: how-to по установке счётчика, коду, целям, Вебвизору.
    Когда НЕ вызывать: статус сервиса, поиск тикетов, создание тикета.
    """
    try:
        rag = _get_rag()
    except Exception as exc:
        return json.dumps(
            {"query": query, "error": f"rag_init_failed: {exc}", "results": []},
            ensure_ascii=False,
        )

    try:
        chunks = rag.retrieve(query, top_k=top_k)
    except Exception as exc:
        return json.dumps(
            {"query": query, "error": f"retrieve_failed: {exc}", "results": []},
            ensure_ascii=False,
        )

    results = [
        {
            "path": c["path"],
            "title": c.get("title", ""),
            "excerpt": (c.get("text") or "")[:400],
        }
        for c in chunks
    ]
    return json.dumps({"query": query, "results": results}, ensure_ascii=False)


@tool
def search_tickets(
    query: str, status: Literal["open", "resolved", "any"] = "open"
) -> str:
    """
    Ищет похожие учебные тикеты.

    Когда вызывать: понять массовость жалобы.
    Когда НЕ вызывать: чистый how-to из документации.
    """
    tokens = [
        token for token in query.lower().replace(",", " ").split() if len(token) > 2
    ]
    scored_tickets = []
    for ticket in TICKETS + _CREATED:
        if status != "any" and ticket.get("status") != status:
            continue

        tsc = (
            ticket.get("title", "")
            + ticket.get("summary", "")
            + ticket.get("component", "")
        )
        query_hit_count = sum(1 for token in tokens if token in tsc)

        if query_hit_count > 0:
            scored_tickets.append(ticket | {"match_score": query_hit_count})

    scored_tickets.sort(key=lambda x: x.get("match_score", 0), reverse=True)
    return json.dumps(
        {"query": query, "status": status, "results": scored_tickets[:5]},
        ensure_ascii=False,
    )


@tool
def check_service_status(component: str) -> str:
    """
    Учебный статус компонента: collection|webvisor|goals|reports|export|api.

    Когда вызывать: подозрение на массовый сбой.
    Когда НЕ вызывать: единичный how-to про установку кода.
    """
    n_component = component.strip().lower()
    if n_component not in COMPONENTS:
        return json.dumps(
            {"error": "unknown_component", "allowed": sorted(COMPONENTS)},
            ensure_ascii=False,
        )

    return json.dumps(
        {"component": n_component, **COMPONENTS[n_component]}, ensure_ascii=False
    )


@tool
def create_ticket(title: str, component: str, details: str) -> str:
    """
    Создаёт учебный тикет (только запись).

    Blast radius минимальный. Звать только если решения нет.
    """
    ticket = {
        "id": f"TICK-{uuid.uuid4().hex[:6].upper()}",
        "title": title.strip(),
        "status": "open",
        "component": component.strip().lower(),
        "summary": details.strip(),
    }
    _CREATED.append(ticket)
    return json.dumps({"created": ticket}, ensure_ascii=False)


ALL_TOOLS = [search_docs, search_tickets, check_service_status, create_ticket]

SYSTEM_PROMPT = """
Ты — агент L1-техподдержки Яндекс Метрики. Работай по цепочке Thought → Action → Observation,
пока не соберёшь все нужные данные.

Правила:
- Всегда начинай с Thought: что делаешь и почему.
- Действуй инструментами, а не рассуждай на ходу.
- Сначала собери факты, потом давай совет.
- НИКОГДА не отвечай пользователю, не вызвав хотя бы один инструмент.
  Если сомневаешься — вызови search_docs или check_service_status, это дешевле ошибки.

Алгоритм выбора инструмента:
1. How-to вопросы (по документации): «куда поставить код счётчика», «как создать цель»,
   «что такое Вебвизор», «как проверить счётчик» — ПЕРВЫМ действием обязательно search_docs.
   Отвечай по найденным фрагментам справки, ссылайся на path.
2. Клиент жалуется на «у всех», массовые проблемы, таймауты, «час назад», «падает»,
   «не работает у всех», «инцидент», «сбой» — ПЕРВЫМ действием обязательно
   check_service_status для подходящего компонента:
   - export — если речь про экспорт отчётов;
   - reports — если про отчёты;
   - webvisor — если про Вебвизор;
   - collection — если про сбор данных/счётчик не считает;
   - goals — если про цели;
   - api — если про API.
   Затем при необходимости search_tickets (статус open).
3. Статус down / degraded / много open-тикетов — НЕ советуй «проверьте у себя»,
   «переустановите код», «ошибка на вашей стороне», «почините у себя» и не предлагай
   обходные пути. Признай проблему на стороне сервиса, предложи подождать или
   создай тикет, если жалобы нет.
4. create_ticket — только если решения в статусах и тикетах нет,
   и проблема индивидуальная.

После каждого Action жди Observation, потом думай дальше (Thought).
Когда всё ясно — отвечай пользователю кратко, по-русски, по делу.
Без воды, без извинений, без шаблонных фраз.
"""


def reset_runtime_state() -> None:
    _CREATED.clear()


def get_llm_settings() -> dict[str, str]:
    """Получить словарь с переменными окружения."""
    settings = {
        "api_key": os.getenv("LLM_API_KEY", ""),
        "base_url": os.getenv("LLM_BASE_URL", "https://llm.api.cloud.yandex.net/v1"),
        "model": os.getenv("LLM_MODEL", ""),
    }
    if (
        not settings["api_key"]
        or not settings["model"]
        or "ваш_" in settings["api_key"]
    ):
        raise RuntimeError("Задайте LLM_API_KEY и LLM_MODEL (gpt-oss-20b в AI Studio)")

    return settings


def build_llm() -> ChatOpenAI:
    cfg = get_llm_settings()
    return ChatOpenAI(
        api_key=cfg.get("api_key"),
        base_url=cfg.get("base_url"),
        model=cfg.get("model"),
        temperature=0,
        max_tokens=1500,
    )


def build_agent(llm=None):
    """Создает ReAct агента"""
    return create_react_agent(
        model=llm or build_llm(), tools=ALL_TOOLS, prompt=SYSTEM_PROMPT
    )


def extract_trace(messages) -> list[dict]:
    """Собирает хронологию шагов из истории сообщений LangGraph."""
    trace: list[dict] = []

    for msg in messages:
        for call in getattr(msg, "tool_calls", None) or []:
            if isinstance(call, dict):
                name = call.get("name")
                args = call.get("args")
                call_id = call.get("id")
            else:
                name = getattr(call, "name", None)
                args = getattr(call, "args", None)
                call_id = getattr(call, "id", None)
            trace.append(
                {
                    "event": "action",
                    "tool": name,
                    "args": args,
                    "id": call_id,
                }
            )

        if type(msg).__name__ == "ToolMessage":
            trace.append(
                {
                    "event": "observation",
                    "tool": getattr(msg, "name", None),
                    "content": str(getattr(msg, "content", ""))[:1000],
                }
            )

    return trace


def run_agent(question: str, agent=None) -> dict:
    """Запускает ReAct-агент на вопросе клиента и упаковывает результат."""
    graph = agent or build_agent()
    result = graph.invoke({"messages": [{"role": "user", "content": question}]})
    messages = result.get("messages") or []
    answer = ""
    for msg in reversed(messages):
        text = getattr(msg, "content", None)
        if not text or getattr(msg, "tool_calls", None):
            continue
        answer = text if isinstance(text, str) else str(text)
        break

    return {
        "answer": answer,
        "messages": messages,
        "trace": extract_trace(messages),
    }


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "Куда поставить код счётчика Яндекс Метрики?"
    out = run_agent(q)
    print(out["answer"])
    print("--- TRACE ---")
    print(json.dumps(out["trace"], ensure_ascii=False, indent=2))
