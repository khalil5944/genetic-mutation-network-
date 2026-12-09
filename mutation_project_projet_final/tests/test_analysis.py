import pytest

import analysis_tools as tools
from mutation_network import (SequenceGraph, compute_pairwise_distances, jaccard_distance, kruskal_forest,
                              profile_distance)

PROFILES = {
    "A": {"A1G", "C2T"}, "B": {"A1G", "C2T", "G3A"}, "C": {"A1G"},          # groupe proche
    "X": {"T9C", "T8C", "T7C", "T6C"}, "Y": {"T9C", "T8C", "T7C"},          # second groupe
    "Z": {f"A{i}G" for i in range(100, 120)},                                # isolé
}


def test_graph_report_values():
    sg = SequenceGraph()
    sg.build_graph(PROFILES, profile_distance, 2)
    r = tools.graph_report(sg.graph)
    assert r["n_nodes"] == 6 and r["n_components"] == 3 and r["n_isolated"] == 1
    assert r["isolated_nodes"] == ["Z"] and r["component_sizes"] == [3, 2, 1]
    assert r["density"] == pytest.approx(2 * r["n_edges"] / 30)
    assert r["average_degree"] == pytest.approx(2 * r["n_edges"] / 6)


def test_graph_report_empty_and_single():
    sg = SequenceGraph()
    assert tools.graph_report(sg.graph)["density"] == 0.0
    sg.add_sample("a")
    r = tools.graph_report(sg.graph)
    assert r["n_nodes"] == 1 and r["n_components"] == 1 and r["density"] == 0.0


def test_verify_forest_passes_and_detects_errors():
    sg = SequenceGraph()
    sg.build_graph(PROFILES, profile_distance, 4)
    res = kruskal_forest(list(sg.node_order), sg.graph.edges(data="weight"))
    assert all(tools.verify_forest(sg.graph, res).values())
    res.mst.pop()                                       # on corrompt le résultat
    assert not all(tools.verify_forest(sg.graph, res).values())


def test_cluster_analysis():
    pairs = compute_pairwise_distances(PROFILES, profile_distance)
    sg = SequenceGraph()
    sg.build_from_pairs(PROFILES, pairs, 2)
    rows = {r["cluster_id"]: r for r in tools.cluster_analysis(PROFILES, sg.graph, profile_distance, pairs)}
    c1 = rows["C1"]
    assert c1["samples"] == "A;B;C" and c1["n_samples"] == 3
    assert c1["shared_mutations"] == "A1G" and c1["max_pairwise_distance"] == 2
    assert c1["avg_pairwise_distance"] == pytest.approx((1 + 1 + 2) / 3)     # A-B=1, A-C=1, B-C=2
    assert c1["medoid"] == "A"                                               # somme des distances minimale (1+1)
    assert rows["C2"]["medoid"] == ""                                       # k=2 : pas de médoïde
    assert rows["C3"]["samples"] == "Z" and rows["C3"]["avg_pairwise_distance"] == ""


def test_cluster_analysis_without_precomputed_pairs():
    sg = SequenceGraph()
    sg.build_graph(PROFILES, jaccard_distance, 0.6)
    rows = tools.cluster_analysis(PROFILES, sg.graph, jaccard_distance)
    assert sum(r["n_samples"] for r in rows) == 6


def test_sensitivity_is_monotonic():
    pairs = compute_pairwise_distances(PROFILES, profile_distance)
    table = tools.threshold_sensitivity(PROFILES, pairs, tools.default_thresholds(pairs))
    assert table["n_edges"].is_monotonic_increasing
    assert table["density"].is_monotonic_increasing
    assert table["n_components"].is_monotonic_decreasing
    assert table["n_isolated"].is_monotonic_decreasing
    assert table.iloc[0]["n_edges"] == 0 or table.iloc[0]["threshold"] > 0
    last = table.iloc[-1]
    assert last["density"] == 1.0 and last["n_components"] == 1 and last["forest_kind"] == "MST"


def test_sensitivity_custom_thresholds_and_forest_edges():
    pairs = compute_pairwise_distances(PROFILES, profile_distance)
    t = tools.threshold_sensitivity(PROFILES, pairs, [2, 0, 2])
    assert list(t["threshold"]) == [0, 2]
    assert (t["forest_edges"] == t["n_nodes"] - t["n_components"]).all()


def test_default_thresholds_cover_range():
    pairs = compute_pairwise_distances(PROFILES, profile_distance)
    th = tools.default_thresholds(pairs)
    assert th[0] == 0 and th[-1] == max(d for *_, d in pairs)
    assert tools.default_thresholds([]) == [0]
    fl = tools.default_thresholds(compute_pairwise_distances(PROFILES, jaccard_distance))
    assert fl[0] == 0 and len(fl) == 11


def test_compare_metrics():
    t = tools.compare_metrics(PROFILES)
    assert set(t["metric"]) == {"symmetric_difference", "jaccard", "dice"}
    assert (t["mst_edges"] == 5).all()
    ref = t[t["metric"] == "symmetric_difference"].iloc[0]
    assert ref["common_edges_with_reference"] == 5


def test_main_runs_end_to_end(tmp_path, capsys):
    import main_analysis
    code = main_analysis.main(["--quiet", "--threshold", "20", "--output-dir", str(tmp_path), "--dpi", "40",
                               "--compare-metrics"])
    assert code == 0
    for name in ("csv/mst_edges.csv", "csv/cluster_summary.csv", "csv/threshold_sensitivity.csv",
                 "figures/mst_network.png", "figures/threshold_vs_components.png",
                 "figures/threshold_vs_density.png", "reports/analysis_report.md"):
        assert (tmp_path / name).exists(), name
    assert "MSF" in capsys.readouterr().out


def test_main_reports_errors(tmp_path, capsys):
    import main_analysis
    assert main_analysis.main(["--input", str(tmp_path / "missing.csv"), "--output-dir", str(tmp_path)]) == 1
    assert "introuvable" in capsys.readouterr().err
