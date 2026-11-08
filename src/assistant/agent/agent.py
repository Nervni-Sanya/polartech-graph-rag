"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import json
import re
from collections.abc import Callable

from assistant.agent.tools import TOOL_SCHEMAS
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.evaluation import fabricated_facts
from assistant.infra.grounding import find_codes
from assistant.infra.llm import LLMClient, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

NOT_FOUND = "В базе знаний не найдено."
ERP_DOWN = "ERP недоступна: данные получить не удалось"
REQUIRED = {s["function"]["name"]: set(s["function"]["parameters"]["required"]) for s in TOOL_SCHEMAS}
WORD_NUMBERS = {
    "один": 1, "одну": 1, "одна": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5,
    "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10,
}  # fmt: skip

SYSTEM = (
    "Ты помощник диспетчера сервисной службы «ПолярТех». Отвечай по-русски и только по результатам инструментов.\n"
    "- Какой узел отказал, какая деталь стоит в модели, чем она заменена и кто поставщик: search_knowledge. "
    "Обзорные вопросы по всему корпусу: summarize_topic.\n"
    "- Остаток и цена: check_stock и get_price, только для номера детали из вопроса или из результатов инструментов. "
    "Если деталь заменена, спрашивай ERP про последнюю деталь цепочки.\n"
    "- Заказ: create_service_order, только если пользователь назвал количество.\n"
    "- Остаток 0 и «данных нет» – разные ответы. Ничего не выдумывай: номера деталей, цены и остатки бери "
    f"только из результатов. Если данных нет, ответь: «{NOT_FOUND}»"
)


def _named_numbers(question: str) -> set[int]:
    digits = {int(n) for n in re.findall(r"(?<![\w-])\d+(?![\w-])", question)}
    words = {value for word, value in WORD_NUMBERS.items() if re.search(rf"\b{word}\b", question.lower())}
    return digits | words


def _execute(tool: Callable[..., dict], args: dict) -> dict:
    for _ in range(3):
        try:
            return tool(**args)
        except ErpUnavailable:
            continue
        except TypeError as exc:
            return {"error": f"неверные аргументы: {exc}"}
    return {"error": ERP_DOWN}


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение».

    Модель получает `TOOL_SCHEMAS` через `llm.chat(..., tools=...)`. Каждый вызов записывается
    в `steps` как `ToolStep`. Агент сам проверяет номер детали в аргументах (он должен встречаться
    в вопросе или в результатах прошлых инструментов), количество в заказе (должно быть названо
    пользователем) и повторные вызовы. При `ErpUnavailable` вызов повторяется до двух раз.
    Заказ создаётся только при `confirm=True`, иначе агент возвращает `needs_confirmation=True`
    и `pending_action`. Перед выдачей ответа коды, цены и остатки сверяются с вопросом
    и результатами инструментов.
    """
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    steps: list[ToolStep] = []
    sources: list[str] = []
    cache: dict[tuple, dict] = {}
    known = set(find_codes(question))
    corrected = False

    while True:
        response = llm.chat(messages, tools=TOOL_SCHEMAS)
        if not response.tool_calls:
            text = response.content.strip()
            tool_text = json.dumps([step.result for step in steps], ensure_ascii=False)
            invented = fabricated_facts(text, question, known, tool_text)
            if invented and not corrected:
                corrected = True
                messages += [
                    response.as_message(),
                    {
                        "role": "user",
                        "content": f"В ответе есть данные, которых нет в вопросе и результатах инструментов: "
                        f"{', '.join(invented)}. Исправь ответ и используй только данные из них.",
                    },
                ]
                continue
            if invented:
                return AgentResult(NOT_FOUND, steps, sources, refused=True)
            return _finish(text, steps, sources)

        messages.append(response.as_message())
        for call in response.tool_calls:
            if len(steps) >= max_steps:
                return _interrupted(steps, sources, max_steps)
            name, args = call.name, call.arguments
            key = (name, json.dumps(args, sort_keys=True, ensure_ascii=False, default=str))
            error = None
            if name not in tools:
                error = f"неизвестный инструмент {name}"
            elif set(args) != REQUIRED[name]:
                error = f"аргументы не разобраны, нужны: {', '.join(sorted(REQUIRED[name]))}"
            elif key not in cache and "part_id" in args and args["part_id"] not in known:
                error = f"номер детали {args['part_id']} не встречался в вопросе и результатах. Вызови search_knowledge"
            elif key not in cache and name == "create_service_order" and args["qty"] not in _named_numbers(question):
                steps.append(ToolStep(name, args, error="количество не названо в вопросе"))
                clarify = f"Сколько штук детали {args['part_id']} заказать?"
                return AgentResult(clarify, steps, sources)

            if error:
                steps.append(ToolStep(name, args, error=error))
                messages.append(tool_message(call, {"error": error}))
                continue

            if key not in cache:
                if name == "create_service_order" and not confirm:
                    text = (
                        f"Готов заказ: {args['qty']} шт. {args['part_id']} на склад {args['warehouse']} "
                        f"для модели {args['model']}. Подтвердите, чтобы оформить."
                    )
                    pending = {"tool": name, "args": args}
                    return AgentResult(text, steps, sources, needs_confirmation=True, pending_action=pending)
                cache[key] = _execute(tools[name], args)
            result = cache[key]
            steps.append(ToolStep(name, args, result=None if "error" in result else result, error=result.get("error")))
            messages.append(tool_message(call, result))
            if "error" not in result:
                known |= set(find_codes(json.dumps(result, ensure_ascii=False)))
                sources += [s for s in result.get("sources", []) if s not in sources]


def _finish(text: str, steps: list[ToolStep], sources: list[str]) -> AgentResult:
    results = [step.result or {} for step in steps]
    useful = [step for step in steps if step.error is None and not (step.result or {}).get("refused")]
    absent = [
        step for step in steps if (step.result or {}).get("refused") or (step.error or "").startswith("данных нет")
    ]
    said_so = text.lower().startswith(NOT_FOUND.lower()[:-1])
    if said_so or (absent and not useful):
        return AgentResult(text if said_so else NOT_FOUND, steps, sources, refused=True)
    if any(step.error == ERP_DOWN for step in steps) and "не удалось" not in text:
        text += " Данные ERP получить не удалось."
    for result in results:
        if result.get("order_id") and result["order_id"] not in text:
            text += f" Номер заказа: {result['order_id']}."
    return AgentResult(text, steps, sources)


def _interrupted(steps: list[ToolStep], sources: list[str], max_steps: int) -> AgentResult:
    learned = "; ".join(f"{s.tool}: {json.dumps(s.result, ensure_ascii=False)}" for s in steps if s.result)
    text = f"Работа прервана: исчерпан лимит в {max_steps} шагов. Успел узнать: {learned or 'ничего'}."
    return AgentResult(text, steps, sources)
