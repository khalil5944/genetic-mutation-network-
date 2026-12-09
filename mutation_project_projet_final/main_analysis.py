"""main_analysis.py
Analyse complète des données réelles (data/reported_mutations.csv).

Étapes :
  1. chargement + validation du CSV (rapport des lignes écartées)
  2. distances de toutes les paires (calculées UNE seule fois) et construction du graphe
  3. table de hachage et Trie
  4. Kruskal pas à pas (compteurs Union-Find exacts) + vérification indépendante + comparaison networkx
  5. analyse des clusters (composantes connexes)
  6. analyse de sensibilité au seuil
  7. (option) comparaison des distances : différence symétrique / Jaccard / Dice
  8. exports CSV, figures PNG et rapport Markdown dans --output-dir

Exécution :  python main_analysis.py
             python main_analysis.py --threshold 20 --min-frequency 1.0
             python main_analysis.py --metric jaccard --compare-metrics
             python main_analysis.py --thresholds 5,10,20,30,40 --quiet
"""
import argparse
import csv
import logging
import sys
import time
from pathlib import Path

import networkx as nx

import analysis_tools as tools
from mutation_network import (DEFAULT_THRESHOLDS, DISTANCES, SET_IMPLEMENTATIONS, DataValidationError, MSTBuilder,
                              MutationTrie, SequenceGraph, compute_pairwise_distances, convert_profiles,
                              get_distance, load_dataset)
from visualization import (compute_layout, draw_mst_tree, draw_network, plot_distance_heatmap, plot_mutation_matrix,
                           plot_sensitivity)

FOLDER = Path(__file__).resolve().parent
log = logging.getLogger("main_analysis")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Kruskal MST/MSF on a mutation network")
    p.add_argument("--input", default=str(FOLDER / "data" / "reported_mutations.csv"), help="fichier CSV des mutations")
    p.add_argument("--metric", choices=sorted(DISTANCES), default="symmetric_difference",
                   help="distance entre échantillons (défaut : différence symétrique, comme la version d'origine)")
    p.add_argument("--threshold", type=float, default=None,
                   help="distance maximale pour une arête (défaut : 60 pour la différence symétrique, "
                        "1.0 pour Jaccard/Dice ; 60 est supérieur à la distance maximale des données réelles : "
                        "le graphe est alors complet)")
    p.add_argument("--set-impl", choices=SET_IMPLEMENTATIONS, default="set",
                   help="structure utilisée pour les profils : set Python (défaut), hashset (table de hachage maison) "
                        "ou bitset (masque de bits) ; les résultats sont identiques")
    p.add_argument("--min-frequency", type=float, default=0.0,
                   help="ignorer les mutations sous ce pourcentage (essayer 0.5 ou 1.0)")
    p.add_argument("--prefix", default="T91", help="préfixe d'étiquette cherché dans le Trie (ex. T91, A74, C9)")
    p.add_argument("--position", default=None, help="préfixe de POSITION cherché dans le Trie (ex. 91)")
    p.add_argument("--sample", default=None, help="échantillon montré dans la démo de la table de hachage")
    p.add_argument("--thresholds", default=None,
                   help="seuils de l'analyse de sensibilité, séparés par des virgules (défaut : calculés "
                        "automatiquement entre 0 et la distance maximale)")
    p.add_argument("--compare-metrics", action="store_true", help="compare les ACM obtenus avec chaque distance")
    p.add_argument("--output-dir", default=str(FOLDER / "results"), help="dossier de sortie")
    p.add_argument("--dpi", type=int, default=200, help="résolution des figures")
    p.add_argument("--seed", type=int, default=42, help="graine de la disposition de repli (spring layout)")
    p.add_argument("--strict", action="store_true", help="erreur si une ligne du CSV est invalide")
    p.add_argument("--drop-empty-samples", action="store_true",
                   help="retirer les échantillons sans mutation après filtrage (ancien comportement)")
    p.add_argument("--quiet", action="store_true", help="n'affiche pas chaque décision de Kruskal")
    return p.parse_args(argv)


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    out = Path(args.output_dir)
    csv_dir, fig_dir, rep_dir = out / "csv", out / "figures", out / "reports"
    metric = args.metric
    distance = get_distance(metric)
    threshold = args.threshold if args.threshold is not None else DEFAULT_THRESHOLDS[metric]

    # --- 1. Chargement et validation -----------------------------------------
    try:
        profiles, load_report = load_dataset(args.input, args.min_frequency, strict=args.strict,
                                             keep_empty_samples=not args.drop_empty_samples)
    except (FileNotFoundError, DataValidationError, ValueError) as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 1
    print("=== Data loading ===")
    print(load_report.summary())
    profiles = convert_profiles(profiles, args.set_impl)
    print(f"Mutation profiles stored as: {args.set_impl}")

    # --- 2. Distances (une seule fois) et graphe ------------------------------
    pairs = compute_pairwise_distances(profiles, distance)
    max_d = max((d for *_, d in pairs), default=0)
    network = SequenceGraph()
    network.build_from_pairs(profiles, pairs, threshold)
    graph = network.graph
    rep = tools.graph_report(graph)
    print(f"\n=== Graph (distance: {metric}, edge if distance <= {threshold:g}) ===")
    print(f"Samples (nodes): {rep['n_nodes']}")
    print(f"Edges: {rep['n_edges']}   density: {rep['density']:.3f}   average degree: {rep['average_degree']:.2f}")
    print(f"Connected components: {rep['n_components']}   sizes: {rep['component_sizes']}")
    print(f"Isolated nodes ({rep['n_isolated']}): {', '.join(rep['isolated_nodes']) or '-'}")
    if pairs and threshold >= max_d:
        print(f"NOTE: the threshold ({threshold:g}) is >= the largest pairwise distance ({max_d:g}): the graph is "
              f"COMPLETE and the threshold filters nothing. Use a lower --threshold to study connectivity.")

    # --- 3. Table de hachage et Trie -----------------------------------------
    print("\n=== Hash table (dict): direct access to a sample ===")
    sample = args.sample if args.sample in network.index else next(iter(network.index), None)
    if args.sample and args.sample not in network.index:
        log.warning("échantillon %r absent des données : démonstration faite avec %r", args.sample, sample)
    if sample is not None:
        print(f"{sample} carries {len(network.index[sample])} mutations")
    trie = MutationTrie(profiles)
    found = trie.search(args.prefix)
    print(f"\n=== Trie: {len(trie)} distinct mutations; those starting with '{args.prefix}': {trie.count(args.prefix)} ===")
    for mutation, samples in found.items():
        print(f"{mutation:8} found in {len(samples)} samples")
    if args.position:
        by_pos = trie.search_position(args.position)
        print(f"Mutations at positions starting with '{args.position}': "
              + (", ".join(sorted(by_pos)) or "none"))
    write_csv(csv_dir / "mutation_sharing.csv", ["Mutation", "N_samples", "Samples"],
              [(m, len(s), ";".join(sorted(s))) for m, s in sorted(trie.search("").items(),
                                                                      key=lambda kv: (-len(kv[1]), kv[0]))])

    # --- 4. Kruskal -----------------------------------------------------------
    print("\n=== Kruskal (our Union-Find: path compression + union by rank) ===")
    builder = MSTBuilder(network)
    start = time.perf_counter()
    mst, rejected = builder.kruskal(verbose=not args.quiet)
    our_time = time.perf_counter() - start
    result = builder.result
    fr = tools.forest_report(result)
    checks = tools.verify_forest(graph, result)

    start = time.perf_counter()
    nx_tree = nx.minimum_spanning_tree(graph, algorithm="kruskal")
    nx_time = time.perf_counter() - start
    print(f"\n=== Result: {fr['kind']} ({'tree: graph connected' if result.is_tree else 'forest: graph NOT connected'}) ===")
    print(f"Selected edges: {fr['n_selected_edges']}   total weight: {fr['total_weight']:g}   components: {fr['n_components']}")
    print(f"Edges examined: {fr['edges_examined']} / {result.n_edges}   (unexamined thanks to early stop: {fr['edges_unexamined']})")
    print(f"Union-Find (exact counters): {fr['find_calls']} find, {fr['union_calls']} union "
          f"({fr['successful_unions']} successful, {fr['failed_unions']} failed = cycles prevented)")
    print("Checks vs independent tests: " + ", ".join(f"{k}={'OK' if v else 'FAIL'}" for k, v in checks.items()))
    print(f"networkx: weight = {nx_tree.size(weight='weight'):g}, edges = {nx_tree.number_of_edges()}")
    print(f"Single-run timings (indicative only, see benchmark.py): ours {our_time * 1000:.3f} ms, "
          f"networkx {nx_time * 1000:.3f} ms (networkx also builds a new graph)")

    # --- 5. Exports de base ---------------------------------------------------
    write_csv(csv_dir / "pairwise_distances.csv", ["Sample_A", "Sample_B", "Distance", "Edge_In_Graph"],
              [(a, b, d, d <= threshold + 1e-12) for a, b, d in pairs])
    write_csv(csv_dir / "mst_edges.csv", ["Sample_A", "Sample_B", "Weight"], mst)
    write_csv(csv_dir / "graph_summary.csv", ["Metric", "Value"],
              [("distance", metric), ("threshold", threshold), ("n_nodes", rep["n_nodes"]), ("n_edges", rep["n_edges"]),
               ("density", round(rep["density"], 6)), ("average_degree", round(rep["average_degree"], 4)),
               ("n_components", rep["n_components"]), ("component_sizes", ";".join(map(str, rep["component_sizes"]))),
               ("n_isolated", rep["n_isolated"]), ("isolated_nodes", ";".join(rep["isolated_nodes"])),
               ("forest_kind", fr["kind"]), ("forest_edges", fr["n_selected_edges"]),
               ("forest_total_weight", fr["total_weight"]), ("find_calls", fr["find_calls"]),
               ("union_calls", fr["union_calls"]), ("successful_unions", fr["successful_unions"]),
               ("failed_unions", fr["failed_unions"]), ("edges_examined", fr["edges_examined"])])

    # --- 5b. Ensembles : ce que partagent les arêtes et les échantillons -----------
    details = tools.edge_set_details(profiles, mst)
    cols_e = ["sample_a", "sample_b", "weight", "n_shared", "n_only_a", "n_only_b", "shared", "only_a", "only_b"]
    write_csv(csv_dir / "mst_edge_details.csv", cols_e, [[d[c] for c in cols_e] for d in details])
    summary = tools.sample_set_summary(profiles)
    write_csv(csv_dir / "sample_set_summary.csv", ["Sample", "N_mutations", "N_unique", "Unique_mutations"],
              [(r["sample"], r["n_mutations"], r["n_unique"], r["unique_mutations"]) for r in summary["samples"]])
    print("\n=== Set operations ===")
    print(f"Union of all profiles (pan-set): {summary['pan_size']} distinct mutations; "
          f"intersection of all profiles (core): {len(summary['core'])} ({', '.join(summary['core']) or '-'})")
    print("Unique mutations per sample (in no other sample): "
          + ", ".join(f"{r['sample']}={r['n_unique']}" for r in summary["samples"]))
    for d in details[:5]:
        print(f"  MST edge {d['sample_a']}-{d['sample_b']} (w={d['weight']:g}): {d['n_shared']} shared, "
              f"{d['n_only_a']} only in {d['sample_a']}, {d['n_only_b']} only in {d['sample_b']}")
    if len(details) > 5:
        print(f"  ... {len(details) - 5} more edges in mst_edge_details.csv")

    # --- 6. Clusters ----------------------------------------------------------
    clusters = tools.cluster_analysis(profiles, graph, distance, pairs)
    cols = ["cluster_id", "n_samples", "samples", "mutations_per_sample", "shared_mutations", "n_shared_mutations",
            "avg_pairwise_distance", "max_pairwise_distance", "medoid"]
    write_csv(csv_dir / "cluster_summary.csv", cols, [[c[k] for k in cols] for c in clusters])
    print("\n=== Clusters (connected components) ===")
    for c in clusters:
        avg = f"{c['avg_pairwise_distance']:.2f}" if c["avg_pairwise_distance"] != "" else "-"
        print(f"{c['cluster_id']}: {c['n_samples']} sample(s) [{c['samples'].replace(';', ', ')}]  "
              f"avg dist = {avg}  max dist = {c['max_pairwise_distance'] if c['max_pairwise_distance'] != '' else '-'}  "
              f"medoid = {c['medoid'] or '-'}")
    print("Caution: a cluster = samples linked by a chain of small distances; this is NOT proof of common "
          "ancestry or transmission.")

    # --- 7. Sensibilité au seuil ---------------------------------------------
    if args.thresholds:
        try:
            thresholds = [float(t) for t in args.thresholds.split(",") if t.strip()]
        except ValueError:
            print(f"ERREUR : --thresholds doit être une liste de nombres (reçu : {args.thresholds!r})", file=sys.stderr)
            return 1
    else:
        thresholds = tools.default_thresholds(pairs)
    sens = tools.threshold_sensitivity(profiles, pairs, thresholds)
    sens.to_csv(csv_dir / "threshold_sensitivity.csv", index=False)
    print("\n=== Threshold sensitivity ===")
    print(sens[["threshold", "n_edges", "n_components", "n_isolated", "density", "forest_edges",
                "forest_total_weight"]].to_string(index=False))

    # --- 8. Comparaison des distances (option) -------------------------------
    metrics_table = None
    if args.compare_metrics:
        metrics_table = tools.compare_metrics(profiles)
        metrics_table.to_csv(csv_dir / "metric_comparison.csv", index=False)
        print("\n=== Metric comparison (MST of the complete graph for each distance) ===")
        print(metrics_table.to_string(index=False))

    # --- 9. Figures -----------------------------------------------------------
    pos = compute_layout(list(profiles), pairs, seed=args.seed)       # même disposition pour toutes les figures
    sub = f"distance: {metric}, edge if distance ≤ {threshold:g}"
    draw_network(graph, pos, profiles, fig_dir / "graph_original.png", "Mutation network (original graph)",
                 color_by_component=False, dpi=args.dpi, subtitle=sub)
    draw_network(graph, pos, profiles, fig_dir / "mst_network.png",
                 f"{fr['kind']} (Kruskal) - total weight = {fr['total_weight']:g}", mst_edges=mst,
                 color_by_component=False, dpi=args.dpi, subtitle=sub, color_mst_by_weight=True)
    draw_network(graph, pos, profiles, fig_dir / "clusters_network.png",
                 f"Clustered network ({rep['n_components']} connected component{'s' if rep['n_components'] != 1 else ''})", mst_edges=mst,
                 color_by_component=True, dpi=args.dpi, subtitle=sub)
    order = draw_mst_tree(list(profiles), mst, profiles, fig_dir / "mst_tree.png",
                          f"{fr['kind']} drawn as a tree - total weight = {fr['total_weight']:g}", dpi=args.dpi)
    plot_distance_heatmap(order, pairs, fig_dir / "distance_heatmap.png", metric.replace("_", " "), dpi=args.dpi)
    plot_mutation_matrix(order, profiles, fig_dir / "mutation_matrix.png", dpi=args.dpi)
    plot_sensitivity(sens, fig_dir, dpi=args.dpi,
                     xlabel=f"distance threshold ({metric.replace('_', ' ')})")
    print(f"\nExported: CSV -> {csv_dir}, figures -> {fig_dir}")

    # --- 10. Rapport Markdown -------------------------------------------------
    write_report(rep_dir / "analysis_report.md", args, metric, threshold, max_d, load_report, rep, fr, checks,
                 clusters, sens, metrics_table, summary, details)
    print(f"Report: {rep_dir / 'analysis_report.md'}")
    return 0


def write_report(path, args, metric, threshold, max_d, load_report, rep, fr, checks, clusters, sens, metrics_table,
                 summary, details):
    """Rapport Markdown : toutes les valeurs viennent du calcul ci-dessus (aucune conclusion écrite en dur)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    L = []
    L.append("# Analysis report (real dataset)\n")
    L.append("_Generated by `main_analysis.py`. Every number comes from the data and parameters below; "
             "this report contains no synthetic benchmark data._\n")
    L.append("## Parameters")
    L.append(f"- input: `{args.input}`\n- distance: `{metric}`\n- edge threshold: {threshold:g} "
             f"(largest pairwise distance in the data: {max_d:g})\n- minimum mutation frequency: {args.min_frequency}%\n")
    L.append("## Data loading")
    L.append("```\n" + load_report.summary() + "\n```\n")
    L.append("## Graph")
    L.append(f"- samples: {rep['n_nodes']}, edges: {rep['n_edges']}, density: {rep['density']:.3f}, "
             f"average degree: {rep['average_degree']:.2f}")
    L.append(f"- connected components: {rep['n_components']} (sizes {rep['component_sizes']})")
    L.append(f"- isolated samples: {rep['n_isolated']} ({', '.join(rep['isolated_nodes']) or 'none'})")
    if rep["n_edges"] == rep["n_nodes"] * (rep["n_nodes"] - 1) // 2 and rep["n_nodes"] > 1:
        L.append(f"- **the graph is complete**: the threshold is not filtering any pair.")
    L.append("")
    L.append(f"## {fr['kind']} (Kruskal)")
    if fr["kind"] == "MST":
        L.append("The graph is connected, so the result is a **minimum spanning tree** (n − 1 edges).")
    else:
        L.append(f"The graph is **not** connected ({fr['n_components']} components), so the result is a "
                 f"**minimum spanning forest** (n − k = {fr['n_selected_edges']} edges); there is no single tree.")
    L.append(f"- selected edges: {fr['n_selected_edges']}, total weight: {fr['total_weight']:g}")
    L.append(f"- edges examined: {fr['edges_examined']} of {fr['edges_examined'] + fr['edges_unexamined']}")
    L.append(f"- Union-Find counters (exact): find = {fr['find_calls']}, union = {fr['union_calls']} "
             f"(successful {fr['successful_unions']}, failed {fr['failed_unions']})")
    L.append("- independent checks: " + ", ".join(f"{k}: {'OK' if v else 'FAIL'}" for k, v in checks.items()) + "\n")
    L.append("## Set operations on the mutation profiles")
    L.append(f"- pan-set (union of all profiles): {summary['pan_size']} distinct mutations; "
             f"total mutation entries: {summary['total_mutations']}")
    L.append(f"- core (intersection of all profiles): {len(summary['core'])} mutation(s) "
             f"({', '.join(summary['core']) or 'none'})")
    L.append("- unique mutations (present in exactly one sample): "
             + ", ".join(f"{r['sample']} = {r['n_unique']}" for r in summary["samples"]))
    L.append("- per selected edge: shared (A ∩ B) and sample-specific (A − B, B − A) counts are in "
             "`csv/mst_edge_details.csv`. For the symmetric-difference distance, weight = |A − B| + |B − A|.\n")
    L.append("## Clusters (connected components)")
    L.append(md_table(["cluster", "n", "samples", "avg dist", "max dist", "medoid", "shared mutations"],
                      [[c["cluster_id"], c["n_samples"], c["samples"].replace(";", ", "),
                        f"{c['avg_pairwise_distance']:.2f}" if c["avg_pairwise_distance"] != "" else "-",
                        c["max_pairwise_distance"] if c["max_pairwise_distance"] != "" else "-",
                        c["medoid"] or "-", c["shared_mutations"].replace(";", ", ") or "-"] for c in clusters]))
    L.append("\n**How to read clusters.** A cluster is a connected component of the threshold graph: its samples are "
             "linked by a chain of pairs whose distance is ≤ the threshold. This is a statement about similarity of "
             "the *reported mutation lists* only. It is **not** evidence of common ancestry, direction of "
             "transmission, or biological relatedness: reported mutations depend on sequencing depth and on the "
             "frequency cutoff, and two samples can share mutations by chance or by recurrent mutation. "
             "Chaining can also join samples that are quite different (see the maximum distance column).\n")
    L.append("## Threshold sensitivity")
    cols = ["threshold", "n_edges", "n_components", "n_isolated", "density", "average_degree", "forest_edges",
            "forest_total_weight"]
    L.append(md_table(cols, [[f"{row[c]:g}" if isinstance(row[c], float) else row[c] for c in cols]
                             for _, row in sens.iterrows()]))
    L.append("\nRaising the threshold can only **add** edges (an edge exists when distance ≤ threshold), so the "
             "number of edges and the density never decrease and the number of connected components never "
             "increases. The table shows where, for this dataset, samples start to join (components decrease) "
             "and where isolated samples get connected. The MSF total weight is only comparable between "
             "thresholds that give the same number of components.\n")
    if metrics_table is not None:
        L.append("## Comparison of distances")
        L.append(md_table(list(metrics_table.columns), metrics_table.values.tolist()))
        L.append("\nWeights are on different scales (integers vs [0, 1]); compare tree structure, not weights. "
                 "With tied weights several MSTs are valid, so the number of common edges depends on the "
                 "deterministic tie-breaking used by our Kruskal.\n")
    L.append("## Figures")
    L.append("`graph_original.png`, `mst_network.png`, `mst_tree.png`, `clusters_network.png`, "
             "`distance_heatmap.png`, `mutation_matrix.png`, `threshold_vs_components.png`, "
             "`threshold_vs_density.png`, `threshold_sensitivity.png` (in `results/figures/`). All network figures "
             "share one layout (2-D projection of the distances: edge length is only approximate).\n")
    path.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
