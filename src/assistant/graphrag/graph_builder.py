"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

import networkx as nx

from assistant.infra.schemas import ExtractionResult


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    graph = nx.DiGraph(conflicts=0)
    for result in results:
        valid = [relation for relation in result.relations if relation.matches_schema()]
        ends = [end for relation in valid for end in (relation.subject, relation.object)]
        for entity in [*result.entities, *ends]:
            if entity.node_id not in graph:
                graph.add_node(entity.node_id, type=entity.type, name=entity.name, sources=set())
            graph.nodes[entity.node_id]["sources"].add(result.chunk_id)
        for relation in valid:
            start, end = relation.subject.node_id, relation.object.node_id
            if not graph.has_edge(start, end):
                graph.add_edge(start, end, type=relation.type, sources=set())
            graph.edges[start, end]["sources"].add(result.chunk_id)

    for _, attrs in graph.nodes(data=True):
        attrs["sources"] = sorted(attrs["sources"])
    for _, _, attrs in graph.edges(data=True):
        attrs["sources"] = sorted(attrs["sources"])
        attrs["weight"] = len(attrs["sources"])

    replaced = [(a, b) for a, b, attrs in graph.edges(data=True) if attrs["type"] == "REPLACED_BY"]
    for a, b in replaced:
        if a < b and graph.has_edge(a, b) and graph.has_edge(b, a) and graph.edges[b, a]["type"] == "REPLACED_BY":
            forward, backward = graph.edges[a, b]["weight"], graph.edges[b, a]["weight"]
            graph.graph["conflicts"] += 1
            if forward >= backward:
                graph.remove_edge(b, a)
            if forward <= backward:
                graph.remove_edge(a, b)
    return graph
