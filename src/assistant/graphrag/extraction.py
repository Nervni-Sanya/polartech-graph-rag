"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json

from assistant.infra.config import vocabulary
from assistant.infra.grounding import CODE_TYPES, canonical_name, code_type, find_codes
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    EXTRACTION_SCHEMA,
    RELATION_SIGNATURES,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)

MEANINGS = {
    "BELONGS_TO": "модель входит в линейку",
    "HAS_PART": "в модели установлена деталь (номер P-...), например в списке «узел – деталь P-1010» руководства",
    "IS_A": "деталь является узлом этого вида",
    "INDICATES": "код ошибки указывает на отказ узла",
    "FIXED_BY": "ошибка устраняется по регламенту",
    "REPLACED_BY": "старая деталь снята с производства, новая указана после неё",
    "SUPPLIED_BY": "деталь поставляет поставщик",
    "FAILED": "только в отчёте о выезде: у модели зафиксирован отказ узла. В руководствах FAILED не бывает",
}

# (текст, [(тип начала, начало, связь, тип конца, конец)])
EXAMPLES = [
    (
        "Деталь P-1042 (пусковое реле) снята с производства. Вместо неё устанавливается P-1042B. "
        "Поставщик P-1042B – «ХолодКомплект».",
        [
            ("Part", "P-1042", "REPLACED_BY", "Part", "P-1042B"),
            ("Part", "P-1042", "IS_A", "Component", "пусковое реле"),
            ("Part", "P-1042B", "SUPPLIED_BY", "Supplier", "ХолодКомплект"),
        ],
    ),
    (
        "# Руководство: витрина AR-210. Витрина входит в линейку «Арктика». "
        "- компрессор – деталь P-1010, поставщик «КомпрессорМаш». "
        "E-11 – компрессор не запускается, отказ узла «компрессор»",
        [
            ("Model", "AR-210", "BELONGS_TO", "ProductLine", "Арктика"),
            ("Model", "AR-210", "HAS_PART", "Part", "P-1010"),
            ("Part", "P-1010", "IS_A", "Component", "компрессор"),
            ("Part", "P-1010", "SUPPLIED_BY", "Supplier", "КомпрессорМаш"),
            ("ErrorCode", "E-11", "INDICATES", "Component", "компрессор"),
        ],
    ),
    (
        "# Отчёт о выезде. Оборудование: витрина AR 320. На панели горел код Е-17. "
        "Диагностика показала отказ узла: пусковое реле.",
        [("Model", "AR-320", "FAILED", "Component", "пусковое реле")],
    ),
]


def _example(text: str, relations: list[tuple]) -> str:
    items = [{"subject_type": a, "subject": b, "type": c, "object_type": d, "object": e} for a, b, c, d, e in relations]
    entities = {(a, b) for a, b, _, _, _ in relations} | {(d, e) for _, _, _, d, e in relations}
    answer = {"entities": [{"type": t, "name": n} for t, n in sorted(entities)], "relations": items}
    return f"Текст: «{text}»\nОтвет: {json.dumps(answer, ensure_ascii=False)}"


def _prompt(vocab: dict[str, list[str]]) -> str:
    meanings = "\n".join(
        f"- {name}: {start} -> {end} – {MEANINGS[name]}" for name, (start, end) in RELATION_SIGNATURES.items()
    )
    words = "\n".join(f"- {kind}: {', '.join(names)}" for kind, names in vocab.items())
    examples = "\n\n".join(_example(text, relations) for text, relations in EXAMPLES)
    return (
        "Извлеки из текста сущности и связи графа знаний. Верни только JSON.\n"
        "Связи (от кого -> к кому, направление важно):\n"
        f"{meanings}\n"
        "Названия линеек, узлов и поставщиков бери только из словаря, узлы пиши в именительном падеже:\n"
        f"{words}\n"
        "Коды пиши как AR-210, P-1042B, E-17, SP-104. Извлекай все связи, которые прямо сказаны в тексте, "
        "для каждой детали и каждого кода. Не добавляй связь, если её концы не названы в этом тексте. "
        "В руководстве для каждой строки «узел – деталь P-xxxx, поставщик «S»» запиши три связи: "
        "модель HAS_PART деталь, деталь IS_A узел, деталь SUPPLIED_BY поставщик. "
        "Если в тексте нет ни одной такой связи, верни пустые списки.\n\n"
        f"{examples}"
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
    models = [code for code in in_text if code_type(code) == "Model"]
    if chunk.doc_id.startswith("manual_") and len(models) == 1:
        model = Entity("Model", models[0])
        parts = {r.subject for r in result.relations if r.type == "IS_A" and r.subject.type == "Part"}
        for part in sorted(parts, key=lambda p: p.name):
            result.relations.append(Relation(model, "HAS_PART", part))
            entities.update({model.node_id: model, part.node_id: part})
    result.entities = list(entities.values())
    return result
