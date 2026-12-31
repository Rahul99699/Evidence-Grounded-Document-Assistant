from typing import Dict, List, Tuple
try:
    import networkx as nx
except ImportError:
    nx = None


class KnowledgeGraphBuilder:
    """Optional NetworkX-based GraphRAG module for entity/relationship traversal."""

    def __init__(self):
        self.graph = nx.DiGraph() if nx else None

    def add_triples(self, triples: List[Tuple[str, str, str]]) -> None:
        if self.graph is None:
            return
        for src, rel, dst in triples:
            self.graph.add_edge(src.strip(), dst.strip(), relation=rel.strip())

    def query_entity(self, entity: str, depth: int = 1) -> List[Dict]:
        if self.graph is None or entity not in self.graph:
            return []
        results = []
        for _, neighbor, data in self.graph.out_edges(entity, data=True):
            results.append({"source": entity, "relation": data.get("relation"), "target": neighbor})
        return results
