"""Инструменты агента. Требование FR-6."""

import re
from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]
PART_ID = re.compile(r"P-\d{4}[A-Z]?")


def _tool(name: str, description: str, properties: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(properties)},
        },
    }


_QUESTION = {"question": {"type": "string", "description": "Вопрос на русском языке"}}
_PART = {"type": "string", "description": "Номер детали, например P-1042 или P-1042B"}
_WAREHOUSE = {"type": "string", "enum": WAREHOUSES, "description": "Склад"}

# Описания пяти инструментов в формате function calling.
TOOL_SCHEMAS: list[dict] = [
    _tool(
        "search_knowledge",
        "Поиск по документам: какой узел отказал, какая деталь стоит в модели, чем она заменена, кто поставщик.",
        _QUESTION,
    ),
    _tool(
        "summarize_topic", "Обзорный вопрос по всему корпусу: что встречается чаще всего, сколько отказов.", _QUESTION
    ),
    _tool(
        "check_stock",
        "Остаток детали на складе в ERP.",
        {"part_id": _PART, "warehouse": _WAREHOUSE},
    ),
    _tool("get_price", "Цена детали в рублях в ERP.", {"part_id": _PART}),
    _tool(
        "create_service_order",
        "Заказ детали на склад для ремонта модели. Выполняется только после подтверждения человеком.",
        {
            "part_id": _PART,
            "warehouse": _WAREHOUSE,
            "qty": {"type": "integer", "description": "Количество штук, больше нуля"},
            "model": {"type": "string", "description": "Код модели, например AR-210"},
        },
    ),
]


def _invalid(part_id=None, warehouse=None, qty=None) -> str | None:
    if part_id is not None and not (isinstance(part_id, str) and PART_ID.fullmatch(part_id)):
        return f"номер детали {part_id!r} не похож на P-1042 или P-1042B"
    if warehouse is not None and warehouse not in WAREHOUSES:
        return f"склад {warehouse!r} не из списка: {', '.join(WAREHOUSES)}"
    if qty is not None and not (isinstance(qty, int) and not isinstance(qty, bool) and qty > 0):
        return f"количество {qty!r} должно быть целым числом больше нуля"
    return None


def _erp(call: Callable[[], dict], part_id: str) -> dict:
    try:
        return call()
    except ErpNotFound:
        return {"error": f"данных нет: деталь {part_id} не найдена в ERP"}
    except ErpRejected as exc:
        return {"error": f"ERP отклонила запрос: {exc}"}


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь.

    Функция проверяет свои аргументы до обращения к ERP: склад из списка, номер детали вида P-1042
    или P-1042B, количество больше нуля. При ошибке возвращает {"error": "..."} и ничего не выполняет.
    `ErpNotFound` и `ErpRejected` превращаются в {"error": "..."} с разным текстом, чтобы исходы
    оставались различимыми. `ErpUnavailable` передаётся дальше: повторы делает агент (FR-8).
    """

    def search_knowledge(question: str) -> dict:
        answer = local_search(question, kb, llm)
        return {"answer": answer.text, "facts": answer.facts, "sources": answer.sources, "refused": answer.refused}

    def summarize_topic(question: str) -> dict:
        answer = global_search(question, kb, llm)
        return {"answer": answer.text, "sources": answer.sources, "refused": answer.refused}

    def check_stock(part_id: str, warehouse: str) -> dict:
        if error := _invalid(part_id=part_id, warehouse=warehouse):
            return {"error": error}
        return _erp(lambda: erp.get_stock(part_id, warehouse), part_id)

    def get_price(part_id: str) -> dict:
        if error := _invalid(part_id=part_id):
            return {"error": error}
        return _erp(lambda: erp.get_price(part_id), part_id)

    def create_service_order(part_id: str, warehouse: str, qty: int, model: str) -> dict:
        if error := _invalid(part_id=part_id, warehouse=warehouse, qty=qty):
            return {"error": error}
        return _erp(lambda: erp.create_order(part_id, warehouse, qty, model), part_id)

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }
