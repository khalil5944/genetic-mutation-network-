import networkx as nx
import pytest

from mutation_network import MSTBuilder, SequenceGraph, kruskal_forest


def nodes_edges(n_nodes, edges):
    return [f"n{i}" for i in range(n_nodes)], [(f"n{u}", f"n{v}", w) for u, v, w in edges]


def test_simple_graph():
    nodes, edges = nodes_edges(4, [(0, 1, 1), (1, 2, 2), (2, 3, 3), (0, 3, 10)])
    r = kruskal_forest(nodes, edges)
    assert r.total_weight == 6 and len(r.mst) == 3 and r.kind == "MST"


def test_graph_with_cycles():
    nodes, edges = nodes_edges(4, [(0, 1, 1), (1, 2, 1), (0, 2, 2), (2, 3, 3)])
    r = kruskal_forest(nodes, edges)
    assert r.total_weight == 5 and len(r.mst) == 3
    assert [(u, v) for u, v, _ in r.rejected] == [("n0", "n2")]      # n0-n2 fermerait un cycle


def test_early_stop_leaves_edges_unexamined():
    nodes, edges = nodes_edges(3, [(0, 1, 1), (1, 2, 2), (0, 2, 3)])
    r = kruskal_forest(nodes, edges)
    assert r.edges_examined == 2 and r.edges_unexamined == 1 and r.rejected == []


def test_disconnected_graph_gives_forest():
    nodes, edges = nodes_edges(5, [(0, 1, 1), (2, 3, 4)])
    r = kruskal_forest(nodes, edges)
    assert r.kind == "MSF" and r.n_components == 3 and len(r.mst) == 2 and r.total_weight == 5
    assert r.edges_unexamined == 0            # pas d'arrêt anticipé : toutes les arêtes sont lues


def test_equal_weights_deterministic_and_valid():
    nodes, edges = nodes_edges(4, [(0, 1, 1), (1, 2, 1), (2, 3, 1), (0, 3, 1), (0, 2, 1)])
    r1, r2 = kruskal_forest(nodes, edges), kruskal_forest(nodes, list(reversed(edges)))
    assert r1.mst == r2.mst                   # même résultat quel que soit l'ordre d'entrée
    assert r1.total_weight == 3 and len(r1.mst) == 3


def test_empty_graph():
    r = kruskal_forest([], [])
    assert r.mst == [] and r.n_components == 0 and r.total_weight == 0 and r.kind == "MSF"


def test_single_node():
    r = kruskal_forest(["a"], [])
    assert r.mst == [] and r.n_components == 1 and r.kind == "MST" and r.edges_examined == 0


def test_isolated_nodes_counted_as_components():
    r = kruskal_forest(["a", "b", "c"], [("a", "b", 2)])
    assert r.n_components == 2 and r.total_weight == 2


def test_self_loop_and_zero_weight():
    r = kruskal_forest(["a", "b"], [("a", "a", 0), ("a", "b", 0)])
    assert len(r.mst) == 1 and r.total_weight == 0
    r = kruskal_forest(["a", "b"], [("a", "a", 0)])      # la boucle ne relie rien
    assert r.mst == [] and r.n_components == 2 and len(r.rejected) == 1


def test_invalid_inputs():
    with pytest.raises(ValueError):
        kruskal_forest(["a"], [("a", "z", 1)])
    with pytest.raises(ValueError):
        kruskal_forest(["a", "a"], [])
    with pytest.raises(ValueError):
        kruskal_forest(["a", "b"], [("a", "b", float("nan"))])


def test_counters_are_exact():
    nodes, edges = nodes_edges(4, [(0, 1, 1), (1, 2, 2), (0, 2, 3), (2, 3, 4), (1, 3, 5)])
    r = kruskal_forest(nodes, edges)
    # arêtes triées : 01 ok, 12 ok, 02 rejetée, 23 ok -> 3 acceptées -> arrêt avant 13
    assert r.edges_examined == 4 and r.edges_unexamined == 1
    s = r.uf_stats
    assert s["union_calls"] == 4 and s["successful_unions"] == 3 and s["failed_unions"] == 1
    assert s["find_calls"] == 2 * s["union_calls"]        # chaque union fait exactement 2 find


@pytest.mark.parametrize("seed", range(20))
def test_matches_networkx_on_random_graphs(seed):
    g = nx.gnp_random_graph(30, 0.15, seed=seed)
    import random
    rng = random.Random(seed)
    for u, v in g.edges:
        g[u][v]["weight"] = rng.randint(1, 5)             # beaucoup d'égalités
    nodes = [str(i) for i in g.nodes]
    edges = [(str(u), str(v), w) for u, v, w in g.edges(data="weight")]
    r = kruskal_forest(nodes, edges)
    ref = nx.minimum_spanning_tree(g)
    assert r.total_weight == ref.size(weight="weight")
    assert len(r.mst) == ref.number_of_edges()
    assert r.n_components == nx.number_connected_components(g)
    forest = nx.Graph()
    forest.add_nodes_from(nodes)
    forest.add_weighted_edges_from(r.mst)
    assert nx.is_forest(forest)                           # pas de cycle
    assert nx.number_connected_components(forest) == r.n_components   # même connexité que le graphe


@pytest.mark.parametrize("union_by,compress", [("rank", True), ("size", True), ("none", True),
                                               ("rank", False), ("none", False)])
def test_all_union_find_variants_give_same_weight(union_by, compress):
    g = nx.gnp_random_graph(40, 0.2, seed=3)
    for u, v in g.edges:
        g[u][v]["weight"] = (u * 7 + v * 3) % 11
    nodes = [str(i) for i in g.nodes]
    edges = [(str(u), str(v), w) for u, v, w in g.edges(data="weight")]
    base = kruskal_forest(nodes, edges)
    other = kruskal_forest(nodes, edges, union_by=union_by, path_compression=compress)
    assert other.total_weight == base.total_weight and other.mst == base.mst


def test_msttbuilder_interface_and_counters():
    sg = SequenceGraph()
    for n in "abc":
        sg.add_sample(n)
    sg.add_edge("a", "b", 1), sg.add_edge("b", "c", 2), sg.add_edge("a", "c", 3)
    b = MSTBuilder(sg)
    mst, rejected = b.kruskal()
    assert sum(w for *_, w in mst) == 3 and rejected == []      # arrêt anticipé avant d'examiner a-c
    assert (b.union_calls, b.successful_unions, b.find_calls) == (2, 2, 4)
    mst2, _ = b.kruskal()                                       # ré-exécutable, compteurs remis à zéro
    assert mst2 == mst and b.union_calls == 2
