"""Сообщества графа и их сводки. Требование FR-3."""

from collections import Counter, defaultdict

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community

SEED = 42
MAX_WORDS = 150


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    parts = nx.community.louvain_communities(graph.to_undirected(), weight="weight", seed=SEED)
    groups = sorted((sorted(part) for part in parts), key=lambda nodes: (-len(nodes), nodes[0]))
    return [Community(number, nodes) for number, nodes in enumerate(groups)]


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    members = set(community.nodes)
    kinds = Counter(graph.nodes[node]["type"] for node in members)
    names = {kind: sorted(graph.nodes[n]["name"] for n in members if graph.nodes[n]["type"] == kind) for kind in kinds}
    edges = sorted(
        ((a, b, attrs) for a, b, attrs in graph.edges(data=True) if a in members),
        key=lambda edge: (-edge[2]["weight"], edge[0], edge[1]),
    )

    failures: dict[str, Counter] = defaultdict(Counter)
    for model, component, attrs in edges:
        if attrs["type"] != "FAILED":
            continue
        for _, line, link in graph.out_edges(model, data=True):
            if link["type"] == "BELONGS_TO":
                failures[graph.nodes[line]["name"]][graph.nodes[component]["name"]] += attrs["weight"]

    lines = ["Состав: " + "; ".join(f"{kind} ({kinds[kind]}): {', '.join(names[kind][:15])}" for kind in kinds)]
    for line, counter in sorted(failures.items()):
        top = ", ".join(f"{component} {count}" for component, count in counter.most_common(3))
        lines.append(f"Отказы в линейке {line} (число отчётов по узлам): {top}")
    lines.append("Самые частые связи (вес = число документов-фрагментов):")
    for a, b, attrs in edges[:30]:
        lines.append(f"{graph.nodes[a]['name']} -{attrs['type']}-> {graph.nodes[b]['name']} (вес {attrs['weight']})")

    prompt = (
        f"Напиши сводку сообщества графа знаний не длиннее {MAX_WORDS} слов: какие сущности входят, "
        "как они связаны и что встречается чаще всего. Используй только факты и числа из данных ниже, "
        "числа не пересчитывай и не придумывай.\n\n" + "\n".join(lines)
    )
    reply = llm.chat([{"role": "user", "content": prompt}], max_tokens=400).content
    return " ".join(reply.split()[:MAX_WORDS])
