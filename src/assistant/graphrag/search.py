"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import itertools
import json

import networkx as nx

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

NOT_FOUND = "В базе знаний не найдено."
MAX_FACT_CHARS = 8000


def _refusal() -> Answer:
    return Answer(NOT_FOUND, refused=True)


def _docs(chunks) -> list[str]:
    return sorted({chunk.split("#")[0] for chunk in chunks})


def _fact(graph: nx.DiGraph, start: str, end: str) -> str:
    return f"{graph.nodes[start]['name']} -{graph.edges[start, end]['type']}-> {graph.nodes[end]['name']}"


def _path_edges(graph: nx.DiGraph, anchors: list[str]) -> list[tuple[str, str]]:
    undirected = graph.to_undirected(as_view=True)
    edges: dict[tuple[str, str], None] = {}
    for a, b in itertools.combinations(anchors, 2):
        for path in sorted(nx.all_simple_paths(undirected, a, b, cutoff=3), key=len):
            for u, v in itertools.pairwise(path):
                edges[(u, v) if graph.has_edge(u, v) else (v, u)] = None
    parts = {node for edge in edges for node in edge if graph.nodes[node]["type"] == "Part"}
    for part in sorted(parts):
        seen, current = {part}, part
        while True:
            nxt = [t for _, t, a in graph.out_edges(current, data=True) if a["type"] == "REPLACED_BY" and t not in seen]
            if not nxt:
                break
            edges[(current, nxt[0])] = None
            seen.add(nxt[0])
            current = nxt[0]
    return list(edges)


def _neighbourhood_edges(graph: nx.DiGraph, anchor: str) -> list[tuple[str, str]]:
    dist = nx.single_source_shortest_path_length(graph.to_undirected(as_view=True), anchor, cutoff=2)
    edges = [(u, v) for u, v in graph.edges if u in dist and v in dist and min(dist[u], dist[v]) <= 1]
    return sorted(edges, key=lambda e: (min(dist[e[0]], dist[e[1]]), -graph.edges[e]["weight"], e))


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    graph = kb.graph
    codes = [f"{code_type(code)}:{code}" for code in find_codes(question)]
    if any(node not in graph for node in codes):
        return _refusal()
    names = [f"{kind}:{name}" for kind, name in find_names(question, kb.vocabulary)]
    anchors = codes + [node for node in names if node in graph and node not in codes]
    if not anchors:
        return _refusal()
    edges = _path_edges(graph, anchors) if len(anchors) > 1 else _neighbourhood_edges(graph, anchors[0])

    facts, used, size = [], [], 0
    for start, end in edges:
        line = f"{len(facts) + 1}. {_fact(graph, start, end)}"
        if size + len(line) + 1 > MAX_FACT_CHARS:
            break
        facts.append(line)
        used.append((start, end))
        size += len(line) + 1
    if not facts:
        return _refusal()

    messages = [
        {
            "role": "system",
            "content": (
                "Отвечай на вопрос только по пронумерованным фактам, например «E-17 -INDICATES-> пусковое реле». "
                "Связи: INDICATES – код ошибки указывает на отказ узла; HAS_PART – в модели установлена деталь; "
                "IS_A – деталь является узлом такого вида; REPLACED_BY – деталь снята с производства и заменена "
                "следующей; SUPPLIED_BY – поставщик детали; FIXED_BY – регламент ремонта; BELONGS_TO – линейка "
                "модели; FAILED – у модели были отказы узла. "
                "Деталь для кода ошибки и модели: узел из INDICATES, затем деталь этой модели с таким узлом "
                "(HAS_PART и IS_A). Если в фактах есть замена детали, назови последнюю деталь цепочки замен. "
                "Не добавляй номера деталей, которых нет в фактах. Ответь одной-двумя фразами без рассуждений. "
                f"Если фактов недостаточно, ответь: «{NOT_FOUND}»"
            ),
        },
        {"role": "user", "content": "Факты:\n" + "\n".join(facts) + f"\n\nВопрос: {question}"},
    ]
    text = llm.chat(messages).content.strip()
    sources = _docs(chunk for edge in used for chunk in graph.edges[edge]["sources"])
    refused = text.lower().startswith("в базе знаний не найдено")
    return Answer(text, sources, [fact.split(". ", 1)[1] for fact in facts], refused)


def _partial(llm: LLMClient, question: str, summary: str) -> dict | None:
    messages = [
        {
            "role": "system",
            "content": (
                "Ответь на вопрос по сводке сообщества графа знаний и оцени полезность сводки для вопроса "
                "числом score от 0 до 10. Если сводка не помогает, score равен 0. "
                'Верни JSON {"answer": "...", "score": 7}.'
            ),
        },
        {"role": "user", "content": f"Сводка:\n{summary}\n\nВопрос: {question}"},
    ]
    try:
        data = json.loads(llm.chat(messages, json_schema=MAP_SCHEMA).content)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("answer"), str):
        return None
    score = data.get("score")
    if isinstance(score, bool) or not isinstance(score, int):
        return None
    return {"answer": data["answer"], "score": score}


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    useful = []
    for community in kb.communities:
        partial = _partial(llm, question, community.summary)
        if partial and partial["score"] > 0:
            useful.append((community, partial))
    if not useful:
        return _refusal()

    useful.sort(key=lambda item: -item[1]["score"])
    listing = "\n".join(f"{n}. {partial['answer']}" for n, (_, partial) in enumerate(useful, start=1))
    messages = [
        {
            "role": "system",
            "content": (
                "Объедини частичные ответы в один итоговый ответ на вопрос. Используй только их содержание, "
                "ничего не добавляй."
            ),
        },
        {"role": "user", "content": f"Частичные ответы:\n{listing}\n\nВопрос: {question}"},
    ]
    text = llm.chat(messages).content.strip()
    graph, chunks = kb.graph, []
    for community, _ in useful:
        members = set(community.nodes)
        heaviest = sorted(
            (attrs for a, _, attrs in graph.edges(data=True) if a in members), key=lambda attrs: -attrs["weight"]
        )[:10]
        chunks += [chunk for attrs in heaviest for chunk in attrs["sources"]]
    return Answer(text, _docs(chunks), refused=text.lower().startswith("в базе знаний не найдено"))
