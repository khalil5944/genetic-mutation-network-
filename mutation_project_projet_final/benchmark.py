"""benchmark.py
Étude expérimentale : efficacité et passage à l'échelle (DONNÉES SYNTHÉTIQUES).

Toutes les données de ce script sont synthétiques (séquences ADN aléatoires générées avec une graine) :
les fichiers de sortie sont préfixés « synthetic_ » et ont une colonne data_source. Seule la ligne
« real » de synthetic_vs_real.csv utilise le jeu de données réel (12 échantillons : trop petit pour
mesurer un passage à l'échelle).

Méthodologie
  - chaque mesure est répétée --repeats fois (+ 1 exécution d'échauffement non comptée) ;
    on rapporte moyenne, médiane, écart-type et minimum ;
  - graines fixes (--seed) : mêmes données à chaque exécution ;
  - étapes mesurées séparément : distances / construction du graphe / Kruskal ;
  - comparaison ÉQUITABLE : notre Kruskal (tri + Union-Find, sur la liste d'arêtes du graphe) est comparé à
    networkx.minimum_spanning_edges consommé en liste (même entrée, même sortie : une liste d'arêtes).
    networkx.minimum_spanning_tree (qui construit en plus un nouveau graphe) est mesuré à part ;
  - le poids total de chaque résultat est comparé à celui de networkx.

Expériences : 1 passage à l'échelle (3 modèles de données) · 2 densité via le seuil · 3 taux de mutation ·
4 graphes aléatoires de densité croissante (Kruskal / Prim) · 5 stratégies d'Union-Find · 6 Trie vs autres
recherches de préfixe.

Exécution :  python benchmark.py                    (≈ 2-3 min)
             python benchmark.py --quick            (démonstration rapide)
             python benchmark.py --repeats 10 --sizes 50,100,200,400
"""
import argparse
import bisect
import platform
import random
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from data_structures import Trie, Universe
from mutation_network import (SequenceGraph, compute_pairwise_distances, convert_profiles, hamming_distance,
                              jaccard_distance, kruskal_forest, load_dataset, profile_distance)
from visualization import BG, EDGE_GREY, INK, MUTED, MST_BLUE, PALETTE, _style_axes

FOLDER = Path(__file__).resolve().parent
SEQ_LENGTH = 40
THRESHOLD = 28            # deux séquences sont reliées si au plus 28 bases diffèrent (valeur d'origine)


# ----------------------------------------------------------------------------
# Données synthétiques
# ----------------------------------------------------------------------------
def _dna(rng, length):
    return "".join(rng.choice("ACGT") for _ in range(length))


def clustered_sequences(n, length=SEQ_LENGTH, n_ancestors=5, rate=0.15, seed=1):
    """n séquences : copies de `n_ancestors` ancêtres, chaque base étant remplacée avec probabilité `rate`.
    (modèle de la version d'origine : 5 ancêtres, 15 %)."""
    rng = random.Random(seed)
    ancestors = [_dna(rng, length) for _ in range(n_ancestors)]
    sequences = {}
    for i in range(n):
        base = rng.choice(ancestors)
        sequences[f"S{i}"] = "".join(rng.choice("ACGT") if rng.random() < rate else b for b in base)
    return sequences


random_sequences = clustered_sequences      # nom de l'ancienne version


def uniform_sequences(n, length=SEQ_LENGTH, seed=1):
    """Séquences indépendantes et uniformes : aucune structure en groupes."""
    rng = random.Random(seed)
    return {f"S{i}": _dna(rng, length) for i in range(n)}


SCENARIOS = {
    "clustered": lambda n, seed: clustered_sequences(n, seed=seed),                        # 5 ancêtres, 15 %
    "uniform_random": lambda n, seed: uniform_sequences(n, seed=seed),                     # aucun groupe
    "similar_profiles": lambda n, seed: clustered_sequences(n, n_ancestors=1, rate=0.05, seed=seed),
}


# ----------------------------------------------------------------------------
# Mesure
# ----------------------------------------------------------------------------
def measure(function, repeats):
    """Exécute `function` (1 échauffement + `repeats` mesures). Retourne les statistiques en secondes."""
    function()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return {"mean": statistics.fmean(times), "median": statistics.median(times),
            "std": statistics.stdev(times) if len(times) > 1 else 0.0, "min": min(times)}


def flat(prefix, stats):
    return {f"{prefix}_{k}_s": round(v, 6) for k, v in stats.items()}


def nx_kruskal_edges(graph):
    return list(nx.minimum_spanning_edges(graph, algorithm="kruskal", data=True))


def nx_prim_edges(graph):
    return list(nx.minimum_spanning_edges(graph, algorithm="prim", data=True))


def own_kruskal(graph):
    return kruskal_forest(list(graph.nodes), graph.edges(data="weight"))


def weight_of(edges):
    return sum(d["weight"] if isinstance(d, dict) else d for *_, d in edges)


# ----------------------------------------------------------------------------
# Expérience 1 : passage à l'échelle
# ----------------------------------------------------------------------------
def scalability_study(sizes, scenario, repeats, seed, threshold=THRESHOLD):
    rows = []
    for n in sizes:
        sequences = SCENARIOS[scenario](n, seed)
        d_stats = measure(lambda: compute_pairwise_distances(sequences, hamming_distance), repeats)
        pairs = compute_pairwise_distances(sequences, hamming_distance)

        def build():
            sg = SequenceGraph()
            sg.build_from_pairs(sequences, pairs, threshold)
            return sg
        b_stats = measure(build, repeats)
        graph = build().graph

        tracemalloc.start()                                 # mémoire : mesure séparée (tracemalloc ralentit)
        build()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()

        own = own_kruskal(graph)
        ref_weight = nx.minimum_spanning_tree(graph, algorithm="kruskal").size(weight="weight")
        row = {"data_source": "synthetic", "scenario": scenario, "n_sequences": n, "seed": seed,
               "repeats": repeats, "threshold": threshold, "n_edges": graph.number_of_edges(),
               "density": round(nx.density(graph), 4) if n > 1 else 0.0,
               "n_components": own.n_components, "graph_memory_MB": round(peak / 1e6, 2)}
        row.update(flat("distances", d_stats))
        row.update(flat("build_graph", b_stats))
        row.update(flat("our_kruskal", measure(lambda: own_kruskal(graph), repeats)))
        row.update(flat("nx_kruskal_edges", measure(lambda: nx_kruskal_edges(graph), repeats)))
        row.update(flat("nx_kruskal_tree", measure(lambda: nx.minimum_spanning_tree(graph, algorithm="kruskal"), repeats)))
        row.update(flat("nx_prim_edges", measure(lambda: nx_prim_edges(graph), repeats)))
        row.update({k: v for k, v in own.uf_stats.items()})
        row["edges_examined"] = own.edges_examined
        row["same_weight_as_networkx"] = bool(abs(own.total_weight - ref_weight) < 1e-9)
        rows.append(row)
        print(f"[{scenario:16}] n={n:5d} E={row['n_edges']:7d} dist={row['distances_median_s']:.3f}s "
              f"build={row['build_graph_median_s']:.3f}s ours={row['our_kruskal_median_s']:.4f}s "
              f"nx(edges)={row['nx_kruskal_edges_median_s']:.4f}s same_weight={row['same_weight_as_networkx']}")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Expériences 2 et 3 : densité (par le seuil) et taux de mutation
# ----------------------------------------------------------------------------
def _kruskal_row(graph, repeats):
    own = own_kruskal(graph)
    row = {"n_edges": graph.number_of_edges(), "density": round(nx.density(graph), 4),
           "n_components": own.n_components,
           "same_weight_as_networkx": bool(abs(own.total_weight - nx.minimum_spanning_tree(graph).size(weight="weight")) < 1e-9)}
    row.update(flat("our_kruskal", measure(lambda: own_kruskal(graph), repeats)))
    row.update(flat("nx_kruskal_edges", measure(lambda: nx_kruskal_edges(graph), repeats)))
    return row


def threshold_density_study(n, repeats, seed, fractions=(0.1, 0.25, 0.4, 0.55, 0.7, 0.85)):
    sequences = clustered_sequences(n, seed=seed)
    pairs = compute_pairwise_distances(sequences, hamming_distance)
    rows = []
    for f in fractions:
        t = round(f * SEQ_LENGTH)
        sg = SequenceGraph()
        sg.build_from_pairs(sequences, pairs, t)
        rows.append({"data_source": "synthetic", "n_sequences": n, "seed": seed, "threshold": t,
                     **_kruskal_row(sg.graph, repeats)})
    return pd.DataFrame(rows)


def mutation_rate_study(n, repeats, seed, rates=(0.02, 0.05, 0.1, 0.2, 0.3, 0.5), threshold=14):
    rows = []
    for r in rates:
        sequences = clustered_sequences(n, rate=r, seed=seed)
        sg = SequenceGraph()
        sg.build_graph(sequences, hamming_distance, threshold)
        rows.append({"data_source": "synthetic", "n_sequences": n, "seed": seed, "mutation_rate": r,
                     "threshold": threshold, **_kruskal_row(sg.graph, repeats)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Expérience 4 : Kruskal contre Prim, graphes aléatoires de densité croissante
# ----------------------------------------------------------------------------
def random_graph_study(n, repeats, seed, densities=(0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0)):
    rows = []
    for p in densities:
        g = nx.gnp_random_graph(n, p, seed=seed)
        rng = random.Random(seed)
        for u, v in g.edges():
            g[u][v]["weight"] = rng.randint(1, 100)
        row = {"data_source": "synthetic", "density": p, "n_nodes": n, "n_edges": g.number_of_edges(), "seed": seed}
        row.update(flat("our_kruskal", measure(lambda: own_kruskal(g), repeats)))
        row.update(flat("nx_kruskal_edges", measure(lambda: nx_kruskal_edges(g), repeats)))
        row.update(flat("nx_prim_edges", measure(lambda: nx_prim_edges(g), repeats)))
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Expérience 5 : stratégies d'Union-Find (même arêtes, même résultat, coût différent)
# ----------------------------------------------------------------------------
def union_find_study(n, repeats, seed):
    g = nx.gnp_random_graph(n, 0.1, seed=seed)
    rng = random.Random(seed)
    for u, v in g.edges():
        g[u][v]["weight"] = rng.randint(1, 100)
    nodes = [str(x) for x in g.nodes]
    edges = [(str(u), str(v), w) for u, v, w in g.edges(data="weight")]
    rows = []
    for union_by, compress in [("none", False), ("none", True), ("rank", False), ("size", False),
                               ("rank", True), ("size", True)]:
        res = kruskal_forest(nodes, edges, union_by=union_by, path_compression=compress)
        row = {"data_source": "synthetic", "n_nodes": n, "n_edges": len(edges), "seed": seed,
               "union_by": union_by, "path_compression": compress, "total_weight": res.total_weight, **res.uf_stats}
        row.update(flat("kruskal", measure(lambda: kruskal_forest(nodes, edges, union_by=union_by,
                                                                  path_compression=compress), repeats)))
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Expérience 6 : Trie contre autres recherches de préfixe
# ----------------------------------------------------------------------------
def trie_study(vocab_sizes, repeats, seed, n_queries=200, prefix_length=3):
    rows = []
    for size in vocab_sizes:
        rng = random.Random(seed)
        labels = set()
        while len(labels) < size:
            labels.add(f"{rng.choice('ACGT')}{rng.randint(1, 30000)}{rng.choice('ACGT')}")
        labels = sorted(labels)
        trie = Trie()
        for lab in labels:
            trie.insert(lab)
        prefixes = [rng.choice(labels)[:prefix_length] for _ in range(n_queries)]

        def q_trie():
            return [trie.keys_with_prefix(p) for p in prefixes]

        def q_linear():
            return [[k for k in labels if k.startswith(p)] for p in prefixes]

        def q_bisect():
            out = []
            for p in prefixes:
                lo = bisect.bisect_left(labels, p)
                hi = bisect.bisect_left(labels, p + "\U0010ffff")
                out.append(labels[lo:hi])
            return out

        def c_trie():
            return [trie.count_prefix(p) for p in prefixes]

        # exactitude : les trois méthodes doivent renvoyer exactement les mêmes listes
        assert q_trie() == q_linear() == q_bisect()
        row = {"data_source": "synthetic", "vocabulary_size": size, "seed": seed, "queries": n_queries,
               "prefix_length": prefix_length, "avg_matches_per_query": round(sum(map(len, q_trie())) / n_queries, 1)}
        for name, fn in [("trie_list", q_trie), ("linear_scan_list", q_linear),
                         ("sorted_bisect_list", q_bisect), ("trie_count_only", c_trie)]:
            s = measure(fn, repeats)
            row[f"{name}_ms_per_query"] = round(s["median"] / n_queries * 1000, 5)
        rows.append(row)
        print(f"[trie] vocab={size:7d} matches/query={row['avg_matches_per_query']:8.1f} "
              f"trie={row['trie_list_ms_per_query']:.4f} ms  linear={row['linear_scan_list_ms_per_query']:.4f} ms  "
              f"bisect={row['sorted_bisect_list_ms_per_query']:.4f} ms  count_only={row['trie_count_only_ms_per_query']:.5f} ms")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Expérience 7 : implémentations d'ensembles (set Python, HashSet maison, BitSet)
# ----------------------------------------------------------------------------
def set_implementation_study(n_profiles, repeats, seed, configs=((200, 10), (200, 50), (2000, 50), (2000, 200))):
    """Distances de toutes les paires de n_profiles profils aléatoires, avec 3 structures d'ensemble.
    configs = (taille de l'univers u, taille d'un profil k). Les trois donnent exactement les mêmes distances
    (vérifié). Le temps de CONVERSION (construction des ensembles) est mesuré séparément."""
    rows = []
    for u, k in configs:
        rng = random.Random(seed)
        labels = [f"A{i}G" for i in range(u)]
        profiles = {f"S{i}": set(rng.sample(labels, k)) for i in range(n_profiles)}
        reference = [d for *_, d in compute_pairwise_distances(profiles, profile_distance)]
        row = {"data_source": "synthetic", "universe_size": u, "profile_size": k, "n_profiles": n_profiles,
               "n_pairs": len(reference), "seed": seed}
        for kind in ("set", "hashset", "bitset"):
            conv = measure(lambda: convert_profiles(profiles, kind), repeats)
            converted = convert_profiles(profiles, kind)
            dist = measure(lambda: compute_pairwise_distances(converted, profile_distance), repeats)
            same = [d for *_, d in compute_pairwise_distances(converted, profile_distance)] == reference
            row[f"{kind}_convert_median_s"] = round(conv["median"], 6)
            row[f"{kind}_symdiff_median_s"] = round(dist["median"], 6)
            row[f"{kind}_symdiff_std_s"] = round(dist["std"], 6)
            row[f"{kind}_same_distances_as_set"] = bool(same)
        rows.append(row)
        print(f"[sets] u={u:5d} k={k:4d}  symdiff: set={row['set_symdiff_median_s']:.4f}s  "
              f"hashset={row['hashset_symdiff_median_s']:.4f}s  bitset={row['bitset_symdiff_median_s']:.4f}s")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Jeu de données réel (référence, 12 échantillons)
# ----------------------------------------------------------------------------
def real_dataset_row(repeats):
    path = FOLDER / "data" / "reported_mutations.csv"
    if not path.exists():
        return pd.DataFrame()
    profiles, _ = load_dataset(path)
    pairs = compute_pairwise_distances(profiles, profile_distance)
    sg = SequenceGraph()
    sg.build_from_pairs(profiles, pairs, 60)
    row = {"data_source": "real", "n_samples": len(profiles), "n_edges": sg.graph.number_of_edges()}
    row.update(flat("distances", measure(lambda: compute_pairwise_distances(profiles, profile_distance), repeats)))
    row.update(flat("our_kruskal", measure(lambda: own_kruskal(sg.graph), repeats)))
    row.update(flat("nx_kruskal_edges", measure(lambda: nx_kruskal_edges(sg.graph), repeats)))
    return pd.DataFrame([row])


# ----------------------------------------------------------------------------
# Graphiques
# ----------------------------------------------------------------------------
def band(ax, x, mean, std, color, label, marker="o", ls="-"):
    ax.plot(x, mean, marker=marker, ls=ls, color=color, label=label)
    ax.fill_between(x, [m - s for m, s in zip(mean, std)], [m + s for m, s in zip(mean, std)], color=color, alpha=0.15)


def make_charts(scale, rates, rand, ufs, trie, path, repeats):
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), facecolor=BG)
    s = scale[scale["scenario"] == "clustered"] if "clustered" in set(scale["scenario"]) else scale
    n = s["n_sequences"]

    ax = axes[0, 0]
    band(ax, n, s["distances_mean_s"], s["distances_std_s"], PALETTE[3], "distances  O(n²·L)")
    band(ax, n, s["build_graph_mean_s"], s["build_graph_std_s"], PALETTE[2], "build graph (from distances)")
    band(ax, n, s["our_kruskal_mean_s"], s["our_kruskal_std_s"], MST_BLUE, "our Kruskal")
    band(ax, n, s["nx_kruskal_edges_mean_s"], s["nx_kruskal_edges_std_s"], PALETTE[4], "networkx Kruskal (edges)", marker="s", ls="--")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title("Time per stage (clustered synthetic data)"); ax.set_xlabel("number of sequences (log)")
    ax.set_ylabel("time in s (log), mean ± std"); ax.legend(frameon=False, labelcolor=MUTED, fontsize=8)

    ax = axes[0, 1]
    for i, (name, g) in enumerate(scale.groupby("scenario")):
        ax.plot(g["n_sequences"], g["our_kruskal_median_s"], marker="o", color=PALETTE[i], label=f"{name} (E up to {int(g['n_edges'].max())})")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title("Our Kruskal, 3 synthetic data models"); ax.set_xlabel("number of sequences (log)")
    ax.set_ylabel("median time in s (log)"); ax.legend(frameon=False, labelcolor=MUTED, fontsize=8)

    ax = axes[0, 2]
    ax.plot(s["n_edges"], s["graph_memory_MB"], marker="o", color=MST_BLUE)
    ax.set_title("Graph memory vs number of edges"); ax.set_xlabel("edges E"); ax.set_ylabel("tracemalloc peak (MB)")

    ax = axes[1, 0]
    ax.plot(rand["n_edges"], rand["our_kruskal_median_s"], marker="o", color=MST_BLUE, label="our Kruskal")
    ax.plot(rand["n_edges"], rand["nx_kruskal_edges_median_s"], marker="s", ls="--", color=PALETTE[4], label="networkx Kruskal")
    ax.plot(rand["n_edges"], rand["nx_prim_edges_median_s"], marker="^", color=PALETTE[2], label="networkx Prim")
    ax.set_title(f"Random graphs, {int(rand['n_nodes'].iloc[0])} nodes: density sweep")
    ax.set_xlabel("edges E (density 0.02 → 1.0)"); ax.set_ylabel("median time (s)"); ax.legend(frameon=False, labelcolor=MUTED, fontsize=8)

    ax = axes[1, 1]
    labels = [f"{r.union_by}\n{'+compr.' if r.path_compression else 'no compr.'}" for r in ufs.itertuples()]
    ax.bar(range(len(ufs)), ufs["parent_steps"], color=[PALETTE[0] if c else EDGE_GREY for c in ufs["path_compression"]])
    ax.set_xticks(range(len(ufs))); ax.set_xticklabels(labels, fontsize=8)
    ax.set_title("Union-Find: parent pointers followed (exact)"); ax.set_ylabel("parent steps (same edges, same MST)")

    ax = axes[1, 2]
    ax.plot(trie["vocabulary_size"], trie["linear_scan_list_ms_per_query"], marker="o", color=PALETTE[4], label="linear scan")
    ax.plot(trie["vocabulary_size"], trie["trie_list_ms_per_query"], marker="o", color=MST_BLUE, label="Trie (list matches)")
    ax.plot(trie["vocabulary_size"], trie["sorted_bisect_list_ms_per_query"], marker="s", color=PALETTE[2], label="sorted list + bisect")
    ax.plot(trie["vocabulary_size"], trie["trie_count_only_ms_per_query"], marker="^", ls="--", color=PALETTE[3], label="Trie count only")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title("Prefix search (3 characters)"); ax.set_xlabel("number of mutation labels (log)"); ax.set_ylabel("ms per query (log)")
    ax.legend(frameon=False, labelcolor=MUTED, fontsize=8)

    for ax in axes.flat:
        _style_axes(ax)
    fig.suptitle("Benchmarks on SYNTHETIC data (never real data)", color=INK)
    fig.text(0.01, 0.005, f"{repeats} repetitions per point after 1 warm-up run; shaded band = ± 1 standard deviation.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)


def make_set_chart(sets, path, repeats):
    fig, ax = plt.subplots(figsize=(9, 5), facecolor=BG)
    labels = [f"u={r.universe_size}\nk={r.profile_size}" for r in sets.itertuples()]
    width = 0.26
    for i, (kind, name) in enumerate([("set", "Python set"), ("hashset", "our HashSet"), ("bitset", "our BitSet")]):
        xs = [j + (i - 1) * width for j in range(len(sets))]
        ax.bar(xs, sets[f"{kind}_symdiff_median_s"], width, color=PALETTE[i], label=name,
               yerr=sets[f"{kind}_symdiff_std_s"], ecolor=MUTED, capsize=2)
    ax.set_xticks(range(len(sets))); ax.set_xticklabels(labels, fontsize=9)
    ax.set_yscale("log")
    ax.set_ylabel("time for all pairs (s, log), median ± std")
    ax.set_title("All-pairs symmetric-difference distance, by set implementation (SYNTHETIC profiles)")
    ax.legend(frameon=False, labelcolor=MUTED)
    _style_axes(ax)
    fig.text(0.01, 0.005, f"u = number of possible mutations, k = mutations per profile; {repeats} repetitions; "
             "conversion time excluded (see CSV).", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)


def write_report(path, args, scale, thr, rates, rand, ufs, trie, real, sets):
    def table(df, cols):
        lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
        for _, r in df.iterrows():
            lines.append("| " + " | ".join(f"{r[c]:g}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
        return "\n".join(lines)
    L = ["# Benchmark report (SYNTHETIC data)\n",
         "_Generated by `benchmark.py`. Numbers are measurements from this run on this machine; nothing is copied "
         "from another run. All data are synthetic except the one row labelled `real`._\n",
         f"- Python {platform.python_version()}, networkx {nx.__version__}, {platform.platform()}",
         f"- repeats: {args.repeats} (+1 warm-up), seed: {args.seed}, sizes: {args.sizes}\n",
         "## Methodology",
         "- Stages timed separately: pairwise distances, graph construction (from precomputed distances), Kruskal.",
         "- Fair comparison: our Kruskal (sort + Union-Find, input = graph edge list) vs "
         "`networkx.minimum_spanning_edges` consumed into a list. `networkx.minimum_spanning_tree` builds a new graph "
         "too, so it is timed separately in the CSV.",
         "- Every result weight is compared with networkx (`same_weight_as_networkx`).",
         "- Union-Find counters are exact counts of calls actually executed.\n",
         "## 1. Scalability (median seconds; full mean/std/min in `synthetic_scalability.csv`)",
         table(scale, ["scenario", "n_sequences", "n_edges", "density", "n_components", "distances_median_s",
                       "build_graph_median_s", "our_kruskal_median_s", "nx_kruskal_edges_median_s",
                       "nx_prim_edges_median_s", "find_calls", "union_calls", "same_weight_as_networkx"]),
         "\n## 2. Density through the threshold (clustered data)",
         table(thr, ["threshold", "n_edges", "density", "n_components", "our_kruskal_median_s", "nx_kruskal_edges_median_s"]),
         "\n## 3. Mutation rate",
         table(rates, ["mutation_rate", "n_edges", "density", "n_components", "our_kruskal_median_s", "nx_kruskal_edges_median_s"]),
         "\n## 4. Random graphs: Kruskal vs Prim (networkx implementations and ours)",
         table(rand, ["density", "n_edges", "our_kruskal_median_s", "nx_kruskal_edges_median_s", "nx_prim_edges_median_s"]),
         "\n## 5. Union-Find strategies (same graph, same result)",
         table(ufs, ["union_by", "path_compression", "find_calls", "union_calls", "parent_steps", "total_weight", "kruskal_median_s"]),
         "\n## 6. Prefix search",
         table(trie, ["vocabulary_size", "avg_matches_per_query", "trie_list_ms_per_query", "linear_scan_list_ms_per_query",
                      "sorted_bisect_list_ms_per_query", "trie_count_only_ms_per_query"])]
    L += ["\n## 7. Set implementations (all-pairs symmetric-difference distance; median seconds)",
          table(sets, ["universe_size", "profile_size", "n_pairs", "set_symdiff_median_s", "hashset_symdiff_median_s",
                       "bitset_symdiff_median_s", "set_convert_median_s", "bitset_convert_median_s",
                       "hashset_same_distances_as_set", "bitset_same_distances_as_set"])]
    if len(real):
        L += ["\n## Real dataset (reference only)", table(real, list(real.columns))]
    L += ["\n## How to read these results",
          "- Differences of a few percent between implementations are within run-to-run noise when the standard "
          "deviation (see CSV) is of the same order. Do not rank implementations on such gaps.",
          "- Our Kruskal and networkx's Kruskal use the same algorithm in pure Python; similar times are expected.",
          "- Prefix search: a sorted list with `bisect` can be faster than our Python Trie when the matches must be listed "
          "(it is a C-level binary search + slice); the Trie's advantage is `count_prefix`, which costs O(prefix length) "
          "without enumerating matches, and incremental insertion without re-sorting.",
          "- Timings depend on the machine, the Python version and the data model; they are not scientific results about mutations."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description="Benchmarks on synthetic data")
    p.add_argument("--repeats", type=int, default=5, help="nombre de répétitions par mesure")
    p.add_argument("--seed", type=int, default=1, help="graine des données synthétiques")
    p.add_argument("--sizes", default="50,100,200,400,800", help="tailles du passage à l'échelle")
    p.add_argument("--scenarios", default=",".join(SCENARIOS), help=f"parmi {list(SCENARIOS)}")
    p.add_argument("--quick", action="store_true", help="version rapide (petites tailles, 2 répétitions)")
    p.add_argument("--output-dir", default=str(FOLDER / "results"))
    args = p.parse_args(argv)
    if args.quick:
        args.repeats, args.sizes = 2, "30,60,120"
    sizes = [int(x) for x in args.sizes.split(",")]
    scenarios = [s.strip() for s in args.scenarios.split(",")]
    for s in scenarios:
        if s not in SCENARIOS:
            print(f"scénario inconnu : {s}", file=sys.stderr)
            return 1
    if args.repeats < 1:
        print("--repeats doit être ≥ 1", file=sys.stderr)
        return 1
    out = Path(args.output_dir)
    csv_dir = out / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "reports").mkdir(parents=True, exist_ok=True)
    mid = sizes[min(2, len(sizes) - 1)]                   # taille moyenne pour les études à n fixe

    print("=== 1. Scalability (synthetic) ===")
    scale = pd.concat([scalability_study(sizes, sc, args.repeats, args.seed) for sc in scenarios], ignore_index=True)
    scale.to_csv(csv_dir / "synthetic_scalability.csv", index=False)
    print(f"\n=== 2. Threshold density (n={mid}) ===")
    thr = threshold_density_study(mid, args.repeats, args.seed)
    thr.to_csv(csv_dir / "synthetic_threshold_density.csv", index=False)
    print(thr[["threshold", "n_edges", "density", "n_components"]].to_string(index=False))
    print(f"\n=== 3. Mutation rate (n={mid}) ===")
    rates = mutation_rate_study(mid, args.repeats, args.seed)
    rates.to_csv(csv_dir / "synthetic_mutation_rate.csv", index=False)
    print(rates[["mutation_rate", "n_edges", "density", "n_components"]].to_string(index=False))
    print("\n=== 4. Random graphs: Kruskal vs Prim ===")
    rand = random_graph_study(100 if args.quick else 400, args.repeats, args.seed)
    rand.to_csv(csv_dir / "synthetic_random_graphs.csv", index=False)
    print(rand[["density", "n_edges", "our_kruskal_median_s", "nx_kruskal_edges_median_s", "nx_prim_edges_median_s"]].to_string(index=False))
    print("\n=== 5. Union-Find strategies ===")
    ufs = union_find_study(100 if args.quick else 400, args.repeats, args.seed)
    ufs.to_csv(csv_dir / "synthetic_union_find_strategies.csv", index=False)
    print(ufs[["union_by", "path_compression", "find_calls", "parent_steps", "total_weight"]].to_string(index=False))
    print("\n=== 6. Trie vs other prefix searches ===")
    trie = trie_study([1000, 10000] if args.quick else [1000, 10000, 100000], args.repeats, args.seed)
    trie.to_csv(csv_dir / "synthetic_trie_search.csv", index=False)
    print("\n=== 7. Set implementations (all-pairs distances) ===")
    sets = set_implementation_study(40 if args.quick else 100, args.repeats, args.seed)
    sets.to_csv(csv_dir / "synthetic_set_implementations.csv", index=False)
    real = real_dataset_row(args.repeats)
    real.to_csv(csv_dir / "real_dataset_timing.csv", index=False)

    make_charts(scale, rates, rand, ufs, trie, out / "figures" / "benchmark_charts.png", args.repeats)
    make_set_chart(sets, out / "figures" / "benchmark_sets.png", args.repeats)
    write_report(out / "reports" / "benchmark_report.md", args, scale, thr, rates, rand, ufs, trie, real, sets)
    print(f"\nExported to {out} (csv/synthetic_*.csv, figures/benchmark_charts.png, reports/benchmark_report.md)")
    print("All results identical to networkx (weight): ", bool(scale["same_weight_as_networkx"].all()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
