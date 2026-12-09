import pytest

from mutation_network import SequenceGraph, jaccard_distance, profile_distance


def build(items, threshold=10, f=profile_distance):
    g = SequenceGraph()
    g.build_graph(items, f, threshold)
    return g


def test_empty_graph():
    g = build({})
    assert g.graph.number_of_nodes() == 0 and g.graph.number_of_edges() == 0


def test_single_node():
    g = build({"S1": {"A1G"}})
    assert list(g.graph.nodes) == ["S1"] and g.graph.number_of_edges() == 0


def test_disconnected_graph_keeps_isolated_nodes():
    items = {"A": {"A1G"}, "B": {"A1G", "C2T"}, "C": {f"A{i}G" for i in range(30, 50)}}
    g = build(items, threshold=2)
    assert set(g.graph.nodes) == {"A", "B", "C"}           # C n'a aucune arête mais reste présent
    assert g.graph.degree("C") == 0
    assert g.graph.number_of_edges() == 1


def test_connected_graph_and_threshold_inclusive():
    items = {"A": {"A1G"}, "B": {"A1G", "C2T"}, "C": {"C2T"}}
    g = build(items, threshold=1)                          # distance <= 1 : arêtes A-B et B-C
    assert g.graph.number_of_edges() == 2
    assert build(items, threshold=0).graph.number_of_edges() == 0


def test_rebuild_resets_graph():
    g = SequenceGraph()
    g.build_graph({"A": {"A1G"}, "B": set()}, profile_distance, 5)
    g.build_graph({"X": {"A1G"}}, profile_distance, 5)
    assert list(g.graph.nodes) == ["X"] and g.graph.number_of_edges() == 0
    assert list(g.index) == ["X"]


def test_duplicate_edges_keep_smallest_weight():
    g = SequenceGraph()
    for n in "AB":
        g.add_sample(n)
    assert g.add_edge("A", "B", 5) is True
    assert g.add_edge("B", "A", 3) is False                # doublon (non orienté)
    assert g.graph.number_of_edges() == 1
    assert g.graph["A"]["B"]["weight"] == 3 and g.duplicate_edges == 1
    g.add_edge("A", "B", 9)
    assert g.graph["A"]["B"]["weight"] == 3


def test_self_loops_are_refused():
    g = SequenceGraph()
    g.add_sample("A")
    assert g.add_edge("A", "A", 0) is False
    assert g.graph.number_of_edges() == 0 and g.self_loops_skipped == 1


def test_zero_weight_edges_are_kept():
    g = build({"A": {"A1G"}, "B": {"A1G"}}, threshold=0)
    assert g.graph.number_of_edges() == 1
    assert g.graph["A"]["B"]["weight"] == 0


def test_invalid_weight_and_threshold():
    g = SequenceGraph()
    g.add_sample("A"), g.add_sample("B")
    for bad in (-1, float("nan"), None):
        with pytest.raises(ValueError):
            g.add_edge("A", "B", bad)
    with pytest.raises(KeyError):
        g.add_edge("A", "Z", 1)
    for bad in (-1, float("nan"), None):
        with pytest.raises(ValueError):
            g.build_graph({"A": set()}, profile_distance, bad)


def test_float_distances_and_pairs_reuse():
    items = {"A": {"A1G", "C2T"}, "B": {"C2T"}, "C": {"G3A"}}
    g = build(items, threshold=0.5, f=jaccard_distance)    # d(A,B) = 0.5
    assert g.graph.number_of_edges() == 1


def test_construction_is_deterministic():
    items = {n: {f"A{i}G" for i in range(k)} for n, k in zip("DCBA", (1, 2, 3, 4))}
    e1 = build(items).get_edges()
    e2 = build(items).get_edges()
    assert e1 == e2 and [n for n in build(items).graph.nodes] == list("DCBA")
