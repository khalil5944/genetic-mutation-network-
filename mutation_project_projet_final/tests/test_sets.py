import random

import pytest

import analysis_tools as tools
from data_structures import BitSet, HashSet, Universe, popcount, union_of_all_but_each
from mutation_network import (convert_profiles, dice_distance, jaccard_distance, profile_distance,
                              compute_pairwise_distances, symmetric_difference_distance)


# ----------------------------------------------------------------------------- HashSet
def test_hashset_basic():
    s = HashSet()
    assert len(s) == 0 and "a" not in s
    assert s.add("a") is True and s.add("a") is False          # doublon ignoré
    assert "a" in s and len(s) == 1
    assert s.discard("a") is True and s.discard("a") is False
    with pytest.raises(KeyError):
        s.remove("zzz")
    assert [] == list(HashSet())


def test_hashset_resizes_and_keeps_everything():
    s = HashSet(buckets=2)
    for i in range(1000):
        s.add(i)
    assert len(s) == 1000 and s.resizes > 0
    assert s.load_factor <= HashSet.MAX_LOAD + 1e-9
    assert all(i in s for i in range(1000)) and 1000 not in s
    assert sorted(s) == list(range(1000))


def test_hashset_algebra_matches_python_sets():
    rng = random.Random(0)
    for _ in range(100):
        a = {rng.randint(0, 30) for _ in range(rng.randint(0, 20))}
        b = {rng.randint(0, 30) for _ in range(rng.randint(0, 20))}
        ha, hb = HashSet(a), HashSet(b)
        assert ha | hb == a | b and ha & hb == a & b and ha - hb == a - b and ha ^ hb == a ^ b
        assert ha.issubset(hb) == a.issubset(b) and ha.isdisjoint(hb) == a.isdisjoint(b)
        assert len(ha ^ hb) == len(a ^ b)


def test_hashset_does_not_modify_operands_and_errors():
    a, b = HashSet("abc"), HashSet("bcd")
    _ = a | b, a & b, a - b, a ^ b
    assert a.sorted() == list("abc") and b.sorted() == list("bcd")
    with pytest.raises(TypeError):
        a | ["x"]
    with pytest.raises(TypeError):
        HashSet([[1]])               # liste = non hashable
    assert [1] not in a              # recherche d'un objet non hashable : simplement absent
    with pytest.raises(ValueError):
        HashSet(buckets=0)
    with pytest.raises(TypeError):
        hash(a)                      # mutable


# ----------------------------------------------------------------------------- BitSet
def test_popcount():
    assert [popcount(x) for x in (0, 1, 2, 3, 255, 2 ** 100 - 1)] == [0, 1, 1, 2, 8, 100]


def test_bitset_basic():
    u = Universe(["c", "a", "b", "d"])
    assert u.labels == ["a", "b", "c", "d"]                       # déterministe : ordre alphabétique
    s = u.encode(["b", "d"])
    assert len(s) == 2 and "b" in s and "a" not in s and "zzz" not in s and 5 not in s
    assert list(s) == ["b", "d"] and s == {"b", "d"} and s == u.encode("db")
    assert len(u.full()) == 4 and len(u.encode([])) == 0
    with pytest.raises(KeyError):
        u.encode(["unknown"])


def test_bitset_algebra_matches_python_sets():
    rng = random.Random(1)
    labels = [f"M{i}" for i in range(200)]               # plus de 64 éléments : entiers à plusieurs mots
    u = Universe(labels)
    for _ in range(100):
        a = set(rng.sample(labels, rng.randint(0, 60)))
        b = set(rng.sample(labels, rng.randint(0, 60)))
        ba, bb = u.encode(a), u.encode(b)
        assert set(ba | bb) == a | b and set(ba & bb) == a & b
        assert set(ba - bb) == a - b and set(ba ^ bb) == a ^ b
        assert ba.issubset(bb) == a.issubset(b) and ba.isdisjoint(bb) == a.isdisjoint(b)
        assert len(ba) == len(a)


def test_bitset_hashable_and_universe_check():
    u1, u2 = Universe("ab"), Universe("ab")
    assert len({u1.encode("a"), u1.encode("a"), u1.encode("b")}) == 2
    with pytest.raises(ValueError):
        u1.encode("a") | u2.encode("a")             # univers différents : refusé
    with pytest.raises(TypeError):
        u1.encode("a") | {"a"}


def test_union_of_all_but_each():
    masks = [0b0011, 0b0110, 0b1000, 0b0000]
    expected = []
    for i in range(len(masks)):
        m = 0
        for j, x in enumerate(masks):
            if j != i:
                m |= x
        expected.append(m)
    assert union_of_all_but_each(masks) == expected
    assert union_of_all_but_each([]) == [] and union_of_all_but_each([5]) == [0]


# ----------------------------------------------------------------------------- distances sur tous les types
PROFILES = {"A": {"A1G", "C2T"}, "B": {"C2T", "G3A", "T4C"}, "C": set(), "D": {"A1G", "C2T"}}


@pytest.mark.parametrize("kind", ["set", "hashset", "bitset"])
@pytest.mark.parametrize("dist", [symmetric_difference_distance, jaccard_distance, dice_distance])
def test_distances_identical_for_all_implementations(kind, dist):
    reference = compute_pairwise_distances(PROFILES, dist)
    converted = convert_profiles(PROFILES, kind)
    got = compute_pairwise_distances(converted, dist)
    assert [(a, b) for a, b, _ in got] == [(a, b) for a, b, _ in reference]
    assert [d for *_, d in got] == pytest.approx([d for *_, d in reference])


def test_empty_sets_all_implementations():
    for kind in ("set", "hashset", "bitset"):
        p = convert_profiles({"x": set(), "y": set()}, kind)
        assert profile_distance(p["x"], p["y"]) == 0 and jaccard_distance(p["x"], p["y"]) == 0.0
        assert dice_distance(p["x"], p["y"]) == 0.0


def test_mixed_types_are_refused():
    hs = convert_profiles(PROFILES, "hashset")
    bs = convert_profiles(PROFILES, "bitset")
    with pytest.raises(TypeError):
        profile_distance(hs["A"], bs["A"])
    with pytest.raises(TypeError):
        profile_distance(hs["A"], {"A1G"})
    other = convert_profiles(PROFILES, "bitset")                    # autre Universe
    with pytest.raises(ValueError):
        profile_distance(bs["A"], other["A"])
    assert profile_distance({"A1G"}, frozenset({"A1G"})) == 0         # set et frozenset restent compatibles


def test_convert_profiles_unknown_kind():
    with pytest.raises(ValueError):
        convert_profiles(PROFILES, "tree")


# ----------------------------------------------------------------------------- analyses d'ensembles
@pytest.mark.parametrize("kind", ["set", "hashset", "bitset"])
def test_sample_set_summary(kind):
    profiles = convert_profiles({"A": {"x", "y", "core"}, "B": {"y", "core"}, "C": {"z", "core"}}, kind)
    r = tools.sample_set_summary(profiles)
    assert r["pan_size"] == 4 and r["core"] == ["core"] and r["total_mutations"] == 7
    uniq = {row["sample"]: row["unique_mutations"] for row in r["samples"]}
    assert uniq == {"A": "x", "B": "", "C": "z"}                  # y est partagé par A et B


def test_sample_set_summary_empty_and_single():
    assert tools.sample_set_summary({})["pan_size"] == 0
    r = tools.sample_set_summary({"A": {"x"}})
    assert r["pan_size"] == 1 and r["core"] == ["x"] and r["samples"][0]["n_unique"] == 1


def test_edge_set_details_weight_equals_symmetric_difference():
    profiles = {"A": {"x", "y"}, "B": {"y", "z", "w"}}
    row = tools.edge_set_details(profiles, [("A", "B", 3)])[0]
    assert (row["n_shared"], row["n_only_a"], row["n_only_b"]) == (1, 1, 2)
    assert row["weight"] == row["n_only_a"] + row["n_only_b"]
    assert row["shared"] == "y" and row["only_a"] == "x" and row["only_b"] == "w;z"


def test_cluster_and_graph_with_bitsets():
    from mutation_network import SequenceGraph
    profiles = convert_profiles({"A": {"x", "y"}, "B": {"x"}, "C": {"q", "r", "s", "t"}}, "bitset")
    sg = SequenceGraph()
    sg.build_graph(profiles, profile_distance, 2)
    rows = tools.cluster_analysis(profiles, sg.graph, profile_distance)
    assert [r["samples"] for r in rows] == ["A;B", "C"] and rows[0]["shared_mutations"] == "x"


# ----------------------------------------------------------------------------- disposition en arbre
def test_tree_layout():
    from visualization import tree_layout
    nodes = ["a", "b", "c", "d", "e", "iso"]
    edges = [("a", "b", 1), ("b", "c", 1), ("b", "d", 1), ("d", "e", 1)]
    pos, order = tree_layout(nodes, edges)
    assert set(pos) == set(nodes) and sorted(order) == sorted(nodes)
    root = [n for n in nodes if pos[n][1] == 0 and n != "iso"]
    assert root == ["b"]                              # centre de l'arbre : racine
    assert pos["e"][1] == -2.0 and pos["iso"][1] == 0.0
    assert len({pos[n][0] for n in nodes}) >= 4       # pas de superposition des feuilles
    assert tree_layout([], []) == ({}, [])
    assert tree_layout(["x"], [])[0] == {"x": (0.0, -0.0)}


def test_cli_gives_identical_results_for_every_set_implementation(tmp_path):
    import main_analysis
    outputs = {}
    for kind in ("set", "hashset", "bitset"):
        out = tmp_path / kind
        assert main_analysis.main(["--quiet", "--threshold", "20", "--set-impl", kind, "--output-dir", str(out),
                                   "--dpi", "40"]) == 0
        outputs[kind] = {name: (out / "csv" / name).read_text() for name in
                         ("mst_edges.csv", "pairwise_distances.csv", "cluster_summary.csv", "mst_edge_details.csv",
                          "sample_set_summary.csv", "threshold_sensitivity.csv")}
        for fig in ("mst_tree.png", "distance_heatmap.png", "mutation_matrix.png"):
            assert (out / "figures" / fig).exists()
    assert outputs["set"] == outputs["hashset"] == outputs["bitset"]
