"""analysis_tools.py
Analyses du réseau : rapport de graphe, vérification de Kruskal, clusters,
sensibilité au seuil, comparaison des distances.

Rien ici n'est « écrit en dur » : toutes les valeurs sont calculées sur les données fournies.
"""
from __future__ import annotations

import math
from itertools import combinations
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import networkx as nx
import pandas as pd

from data_structures import Universe, popcount, union_of_all_but_each
from mutation_network import (DISTANCES, Edge, KruskalResult, SequenceGraph, compute_pairwise_distances,
                              kruskal_forest)

EPS = 1e-9


# ============================================================================
# Rapport de graphe
# ============================================================================
def graph_report(graph: nx.Graph) -> Dict[str, object]:
    """Statistiques descriptives d'un graphe (vide, à un nœud ou non connexe acceptés)."""
    n, e = graph.number_of_nodes(), graph.number_of_edges()
    components = sorted((sorted(c) for c in nx.connected_components(graph)),
                        key=lambda c: (-len(c), c[0]))
    isolated = sorted(node for node, deg in graph.degree() if deg == 0)
    return {
        "n_nodes": n,
        "n_edges": e,
        "n_components": len(components),
        "component_sizes": [len(c) for c in components],
        "components": components,
        "isolated_nodes": isolated,
        "n_isolated": len(isolated),
        "density": (2 * e / (n * (n - 1))) if n > 1 else 0.0,        # E / (n(n-1)/2)
        "average_degree": (2 * e / n) if n else 0.0,
    }


def forest_report(result: KruskalResult) -> Dict[str, object]:
    """Résumé de la sortie de Kruskal. MST si le graphe est connexe, MSF sinon."""
    return {
        "kind": result.kind,
        "n_selected_edges": len(result.mst),
        "total_weight": result.total_weight,
        "n_components": result.n_components,
        "edges_examined": result.edges_examined,
        "edges_unexamined": result.edges_unexamined,
        **result.uf_stats,
    }


def verify_forest(graph: nx.Graph, result: KruskalResult) -> Dict[str, bool]:
    """Vérifie un résultat de Kruskal avec des tests INDÉPENDANTS de notre Union-Find :
      same_weight_as_networkx : poids total égal à celui de networkx
      edge_count_ok           : |arêtes| = n − k (k = composantes du graphe)
      acyclic                 : la sélection est une forêt (testé par networkx)
      same_connectivity       : mêmes composantes que le graphe d'origine
    """
    selected = nx.Graph()
    selected.add_nodes_from(graph.nodes)
    selected.add_weighted_edges_from(result.mst)
    k = nx.number_connected_components(graph)
    reference = nx.minimum_spanning_tree(graph, algorithm="kruskal")          # forêt si non connexe
    same_components = ({frozenset(c) for c in nx.connected_components(graph)}
                       == {frozenset(c) for c in nx.connected_components(selected)})
    return {
        "same_weight_as_networkx": math.isclose(result.total_weight, reference.size(weight="weight"),
                                                rel_tol=1e-9, abs_tol=EPS),
        "edge_count_ok": len(result.mst) == graph.number_of_nodes() - k,
        "acyclic": nx.is_forest(selected) if graph.number_of_nodes() else True,
        "same_connectivity": same_components,
    }


# ============================================================================
# Clusters (composantes connexes)
# ============================================================================
def distance_lookup(pairs: Iterable[Edge]) -> Dict[frozenset, float]:
    """{frozenset({a, b}) : distance} pour retrouver une distance déjà calculée en O(1)."""
    return {frozenset((a, b)): d for a, b, d in pairs}


def cluster_analysis(profiles: Mapping[str, set], graph: nx.Graph, distance_function: Callable,
                     pairs: Optional[Iterable[Edge]] = None) -> List[Dict[str, object]]:
    """Une ligne par composante connexe (cluster) du graphe.

    Colonnes : cluster_id, n_samples, samples, mutations_per_sample, shared_mutations,
    n_shared_mutations, avg_pairwise_distance, max_pairwise_distance, medoid.

    - Distances : prises dans `pairs` si fourni (sinon recalculées), O(k²) par cluster de k échantillons.
    - Médoïde : l'échantillon dont la somme des distances aux autres est minimale
      (l'échantillon le plus « central » au sens de la distance choisie ; ex æquo -> ordre alphabétique).
      Il n'est donné que pour k ≥ 3 : pour k = 2 les deux échantillons sont symétriques.
    - Mutations partagées : intersection des profils de TOUS les membres (k ≥ 2).

    ATTENTION : un cluster = composante connexe du graphe de seuil. Cela signifie « reliés par une
    chaîne d'échantillons proches », pas « descendent du même ancêtre » ni « transmission ».
    """
    lookup = distance_lookup(pairs) if pairs is not None else {}

    def dist(a: str, b: str) -> float:
        key = frozenset((a, b))
        if key not in lookup:
            lookup[key] = distance_function(profiles[a], profiles[b])
        return lookup[key]

    components = sorted((sorted(c) for c in nx.connected_components(graph)), key=lambda c: (-len(c), c[0]))
    rows = []
    for i, members in enumerate(components, start=1):
        k = len(members)
        pair_d = [dist(a, b) for a, b in combinations(members, 2)]
        shared = sorted(set.intersection(*(set(profiles[m]) for m in members))) if k >= 2 else []
        medoid = ""
        if k >= 3:
            medoid = min(members, key=lambda m: (sum(dist(m, o) for o in members if o != m), m))
        rows.append({
            "cluster_id": f"C{i}",
            "n_samples": k,
            "samples": ";".join(members),
            "mutations_per_sample": ";".join(f"{m}:{len(profiles[m])}" for m in members),
            "shared_mutations": ";".join(shared),
            "n_shared_mutations": len(shared) if k >= 2 else "",
            "avg_pairwise_distance": (sum(pair_d) / len(pair_d)) if pair_d else "",
            "max_pairwise_distance": max(pair_d) if pair_d else "",
            "medoid": medoid,
        })
    return rows


# ============================================================================
# Sensibilité au seuil
# ============================================================================
def default_thresholds(pairs: Sequence[Edge], max_points: int = 12) -> List[float]:
    """Seuils par défaut, calculés à partir des distances observées (pas fixés à l'avance) :
    de 0 à la distance maximale (où le graphe devient complet), environ `max_points` valeurs."""
    distances = [d for _, _, d in pairs]
    if not distances:
        return [0]
    hi = max(distances)
    if all(float(d).is_integer() for d in distances):
        step = max(1, math.ceil(hi / max_points))
        values = list(range(0, int(hi) + 1, step))
        if values[-1] != int(hi):
            values.append(int(hi))
        return values
    return [round(hi * i / 10, 4) for i in range(11)]


def threshold_sensitivity(profiles: Mapping[str, object], pairs: Sequence[Edge],
                          thresholds: Sequence[float]) -> pd.DataFrame:
    """Pour chaque seuil : nœuds, arêtes, composantes, isolés, densité, degré moyen, arêtes et poids
    de l'ACM/FCM. Les distances (`pairs`) sont calculées UNE fois ; chaque seuil coûte O(P log P)."""
    rows = []
    for t in sorted(set(thresholds)):
        sg = SequenceGraph()
        sg.build_from_pairs(profiles, pairs, t)
        report = graph_report(sg.graph)
        result = kruskal_forest(list(sg.node_order), sg.graph.edges(data="weight"))
        rows.append({
            "threshold": t,
            "n_nodes": report["n_nodes"],
            "n_edges": report["n_edges"],
            "n_components": report["n_components"],
            "largest_component": max(report["component_sizes"], default=0),
            "n_isolated": report["n_isolated"],
            "density": round(report["density"], 6),
            "average_degree": round(report["average_degree"], 4),
            "forest_kind": result.kind,
            "forest_edges": len(result.mst),
            "forest_total_weight": result.total_weight,
        })
    return pd.DataFrame(rows)


# ============================================================================
# Comparaison des distances
# ============================================================================
def compare_metrics(profiles: Mapping[str, set], metrics: Sequence[str] = tuple(DISTANCES),
                    reference: str = "symmetric_difference") -> pd.DataFrame:
    """Calcule l'ACM du graphe COMPLET pour chaque distance et les compare à la distance de référence.

    Les échelles diffèrent (entiers vs [0,1]) : on ne compare donc pas les poids entre eux, mais
    la STRUCTURE des arbres : arêtes en commun avec la référence et sommet de plus fort degré.
    Remarque : s'il y a des poids égaux, plusieurs ACM sont valides ; le recouvrement est calculé
    avec le départage déterministe de notre Kruskal.
    """
    names = list(profiles)
    trees: Dict[str, KruskalResult] = {}
    for metric in metrics:
        pairs = compute_pairwise_distances(profiles, DISTANCES[metric])
        trees[metric] = kruskal_forest(names, pairs)
    ref_edges = {frozenset((u, v)) for u, v, _ in trees[reference].mst} if reference in trees else set()
    rows = []
    for metric, result in trees.items():
        edges = {frozenset((u, v)) for u, v, _ in result.mst}
        degree: Dict[str, int] = {n: 0 for n in names}
        for u, v, _ in result.mst:
            degree[u] += 1
            degree[v] += 1
        hub = max(names, key=lambda n: (degree[n], n)) if names else ""
        rows.append({
            "metric": metric,
            "mst_edges": len(result.mst),
            "mst_total_weight": round(result.total_weight, 6) if isinstance(result.total_weight, float)
            else result.total_weight,
            "common_edges_with_reference": len(edges & ref_edges) if ref_edges or reference in trees else "",
            "reference": reference,
            "max_degree_in_mst": degree[hub] if names else 0,
            "max_degree_sample": hub,
        })
    return pd.DataFrame(rows)


# ============================================================================
# Manipulation d'ensembles : ce que les arêtes et les échantillons partagent
# ============================================================================
def edge_set_details(profiles: Mapping[str, object], edges: Iterable[Edge]) -> List[Dict[str, object]]:
    """Pour chaque arête (A,B) : mutations communes (A ∩ B), propres à A (A − B), propres à B (B − A).
    Cela donne un SENS à une arête : pour la différence symétrique, poids = |A−B| + |B−A|.
    (Mutations rapportées, pas une preuve d'évolution : voir les limites du README.)"""
    rows = []
    for a, b, w in edges:
        sa, sb = set(profiles[a]), set(profiles[b])
        shared, only_a, only_b = sa & sb, sa - sb, sb - sa
        rows.append({"sample_a": a, "sample_b": b, "weight": w,
                     "n_shared": len(shared), "n_only_a": len(only_a), "n_only_b": len(only_b),
                     "shared": ";".join(sorted(shared)), "only_a": ";".join(sorted(only_a)),
                     "only_b": ";".join(sorted(only_b))})
    return rows


def sample_set_summary(profiles: Mapping[str, object]) -> Dict[str, object]:
    """Résumé par échantillon avec des opérations sur ensembles en O(n) opérations de masques :
      n_mutations      |A|
      n_unique         mutations portées par cet échantillon et AUCUN autre  (A − union des autres)
    et au niveau du jeu : noyau (intersection de tous), pan-ensemble (union de tous).
    « Union des autres » est calculée pour tous les échantillons d'un coup (préfixes/suffixes), au lieu
    de refaire n−1 unions pour chacun."""
    names = list(profiles)
    universe = Universe.from_profiles(profiles)
    masks = [universe.encode(profiles[n]).mask for n in names]
    others = union_of_all_but_each(masks)
    union_mask = 0
    core_mask = (1 << len(universe)) - 1 if masks else 0
    for m in masks:
        union_mask |= m
        core_mask &= m
    rows = []
    for name, m, o in zip(names, masks, others):
        unique = m & ~o
        rows.append({"sample": name, "n_mutations": popcount(m), "n_unique": popcount(unique),
                     "unique_mutations": ";".join(universe.labels[i] for i in range(len(universe)) if (unique >> i) & 1)})
    core = [universe.labels[i] for i in range(len(universe)) if (core_mask >> i) & 1]
    return {"samples": rows, "pan_size": popcount(union_mask), "core": core,
            "total_mutations": sum(r["n_mutations"] for r in rows)}
