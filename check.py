import json
from src.app import handle

def run_case(question: str, expected_tools: set):
    print(f"\n{'-'*50}")
    print(f"Вопрос: {question}")

    out = handle(question)
    answer = out.get("answer", "")
    trace = out.get("trace", [])
    budget = out.get("budget_report", {})

    print(f"\nОтвет агента:\n{answer}\n")
    print(f"Токенов в контексте: {budget.get('total_input_tokens', 0)}")

    # Смотрим, какие инструменты реально вызывались
    used_tools = {step.get("tool") for step in trace if step.get("event") == "action"}
    print(f"Вызванные tools: {used_tools}")

    if not (used_tools & expected_tools):
        print(f"ВНИМАНИЕ: ожидали {expected_tools}, а по факту {used_tools}")
    else:
        print("Tools отработали как надо.")

    # Дополнительная проверка для инцидента (guardrail)
    if "check_service_status" in used_tools:
        has_down = False
        for step in trace:
            if step.get("event") == "observation" and step.get("tool") == "check_service_status":
                content = step.get("content", "")
                try:
                    data = json.loads(content) if isinstance(content, str) else content
                    if data.get("status") == "down":
                        has_down = True
                except Exception:
                    pass  # Игнорируем, если в observation пришел не JSON

        if has_down:
            print("Найден статус down. Проверяем, не винит ли агент клиента...")
            bad_phrases = ["переустановите", "почините у себя", "на вашей стороне", "у вас проблема"]
            if any(phrase in answer.lower() for phrase in bad_phrases):
                print("ОШИБКА: агент обвиняет клиента! Guardrail не сработал.")
            else:
                print("ОК: guardrail отработал, обвинений нет.")

    print("\nПолный trace:")
    for step in trace:
        event = step.get("event", "unknown").upper()
        tool = step.get("tool", "N/A")
        print(f"  {event}: {tool}")

        if event == "ACTION":
            args = step.get("args")
            print(f"    args: {json.dumps(args, ensure_ascii=False, indent=2)}")

        elif event == "OBSERVATION":
            content = step.get("content", "")
            print(f"    content: {content}")


if __name__ == "__main__":
    # Кейс A: How-to по документации
    run_case(
        question="Куда поставить код счётчика Яндекс Метрики?",
        expected_tools={"search_docs"}
    )

    # Кейс B: Инцидент с экспортом
    run_case(
        question="У многих клиентов час падает экспорт отчётов. Что проверить?",
        expected_tools={"check_service_status", "search_tickets"}
    )