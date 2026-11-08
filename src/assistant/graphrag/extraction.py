"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json

from assistant.infra.config import vocabulary
from assistant.infra.grounding import CODE_TYPES, canonical_name, find_codes
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    EXTRACTION_SCHEMA,
    RELATION_SIGNATURES,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)

EXAMPLE = {
    "entities": [{"type": "Part", "name": "P-1042"}, {"type": "Part", "name": "P-1042B"}],
    "relations": [
        {
            "subject_type": "Part",
            "subject": "P-1042",
            "type": "REPLACED_BY",
            "object_type": "Part",
            "object": "P-1042B",
        },
        {
            "subject_type": "Part",
            "subject": "P-1042",
            "type": "IS_A",
            "object_type": "Component",
            "object": "пусковое реле",
        },
    ],
}


def _prompt(vocab: dict[str, list[str]]) -> str:
    directions = "\n".join(f"- {name}: {start} -> {end}" for name, (start, end) in RELATION_SIGNATURES.items())
    words = "\n".join(f"- {kind}: {', '.join(names)}" for kind, names in vocab.items())
    return (
        "Извлеки из текста сущности и связи графа знаний. Верни только JSON.\n"
        "Связи (от кого -> к кому, направление важно):\n"
        f"{directions}\n"
        "Названия линеек, узлов и поставщиков бери только из словаря, узлы пиши в именительном падеже:\n"
        f"{words}\n"
        "Коды пиши как AR-210, P-1042B, E-17, SP-104. Извлекай только то, что прямо сказано в тексте. "
        "Если в тексте нет ни одной такой связи, верни пустые списки.\n"
        "Пример. Текст: «Деталь P-1042 (пусковое реле) снята с производства. Вместо неё устанавливается P-1042B.» "
        f"Ответ: {json.dumps(EXAMPLE, ensure_ascii=False)}"
    )


def _parse(content: str) -> dict | None:
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    entities, relations = data.get("entities"), data.get("relations")
    if not isinstance(entities, list) or not isinstance(relations, list):
        return None
    for item in entities:
        if not isinstance(item, dict) or not all(isinstance(item.get(k), str) for k in ("type", "name")):
            return None
    keys = ("subject_type", "subject", "type", "object_type", "object")
    for item in relations:
        if not isinstance(item, dict) or not all(isinstance(item.get(k), str) for k in keys):
            return None
    return data


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через `llm.chat(..., json_schema=EXTRACTION_SCHEMA)`. Запрос описывает схему
    с направлением каждой связи и содержит хотя бы один пример. Всё, что не подтверждается текстом,
    отбрасывается и считается в `dropped`: код, которого нет в чанке, название не из словаря,
    связь с отброшенным концом. Пригодятся `find_codes` и `canonical_name` из `assistant.infra.grounding`.
    Функция не падает ни на каком ответе модели: одна повторная попытка, затем пустой результат.
    """
    vocab = vocabulary()
    messages = [{"role": "system", "content": _prompt(vocab)}, {"role": "user", "content": chunk.text}]
    data = None
    for _ in range(2):
        reply = llm.chat(messages, json_schema=EXTRACTION_SCHEMA, max_tokens=2048).content
        data = _parse(reply)
        if data is not None:
            break
        messages = [
            *messages,
            {"role": "assistant", "content": reply},
            {
                "role": "user",
                "content": "Ответ не соответствует схеме. Верни только JSON с полями entities и relations.",
            },
        ]
    result = ExtractionResult(chunk.chunk_id, chunk.doc_id)
    if data is None:
        return result

    in_text = set(find_codes(chunk.text))

    def resolve(entity_type: str, raw: str) -> Entity | None:
        name = canonical_name(entity_type, raw, vocab)
        if name is None or (entity_type in CODE_TYPES and name not in in_text):
            return None
        return Entity(entity_type, name)

    entities: dict[str, Entity] = {}
    for item in data["entities"]:
        entity = resolve(item["type"], item["name"])
        if entity:
            entities[entity.node_id] = entity
        else:
            result.dropped += 1
    for item in data["relations"]:
        start = resolve(item["subject_type"], item["subject"])
        end = resolve(item["object_type"], item["object"])
        if start and end:
            result.relations.append(Relation(start, item["type"], end))
            entities.update({start.node_id: start, end.node_id: end})
        else:
            result.dropped += 1
    result.entities = list(entities.values())
    return result
