"""visualization.py
Figures du projet (matplotlib + networkx). Toutes les figures d'un même jeu de données
utilisent LA MÊME disposition des nœuds (compute_layout), pour pouvoir être comparées.

Lecture des figures du réseau :
  - la position des nœuds est une projection 2D des distances (Kamada-Kawai) : des nœuds proches
    à l'écran sont en général proches en distance, mais une projection 2D n'est jamais exacte ;
  - la longueur d'une arête n'est donc PAS la valeur exacte de son poids : lire le poids écrit.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")                       # dessine dans un fichier, sans fenêtre
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.lines import Line2D
from matplotlib import cm, colors as mcolors

from mutation_network import Edge

INK, MUTED, GRID, BG, EDGE_GREY, MST_BLUE = "#0b0b0b", "#52514e", "#e4e3de", "#fcfcfb", "#b9b8b2", "#2a78d6"
# palette Okabe-Ito (lisible aussi en cas de daltonisme)
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#F0E442", "#999999"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]
CAPTION = ("Node positions: 2-D projection of the pairwise distances (same layout in all figures); "
           "read the edge labels for exact weights.")


# ----------------------------------------------------------------------------
def compute_layout(names: Sequence[str], pairs: Iterable[Edge], seed: int = 42) -> Dict[str, Tuple[float, float]]:
    """Disposition fixe des nœuds, calculée à partir de TOUTES les distances (indépendante du seuil).
    Kamada-Kawai : les distances du dessin approchent les distances réelles. Repli : spring_layout."""
    names = list(names)
    if not names:
        return {}
    if len(names) == 1:
        return {names[0]: (0.0, 0.0)}
    dist = {n: {} for n in names}
    pairs = list(pairs)
    floor = 0.02 * max((d for _, _, d in pairs), default=1.0) or 1e-3     # évite une distance nulle
    for a, b, d in pairs:
        dist[a][b] = dist[b][a] = max(d, floor)
    try:
        for n in names:
            dist[n][n] = 0.0
        pos = nx.kamada_kawai_layout(nx.Graph(((a, b) for a, b, _ in pairs)), dist=dist)
    except Exception:                                      # scipy absent ou cas dégénéré
        g = nx.Graph()
        g.add_nodes_from(names)
        g.add_weighted_edges_from(((a, b, 1.0 / max(d, floor)) for a, b, d in pairs))
        pos = nx.spring_layout(g, weight="weight", seed=seed)
    return {n: (float(pos[n][0]), float(pos[n][1])) for n in names}


def _style_axes(ax) -> None:
    ax.set_facecolor(BG)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.title.set_color(INK)
    ax.title.set_fontsize(11)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.tick_params(colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(EDGE_GREY)


def _fmt(w) -> str:
    return f"{w:g}" if isinstance(w, float) else str(w)


def _edge_norm_cmap(weights):
    """Échelle de couleurs des arêtes : clair = poids faible (proche), foncé = poids élevé (éloigné).
    On utilise la partie 25 %-100 % de la palette pour que le minimum ne soit pas presque blanc ;
    l'échelle (et la barre de couleur) va exactement de min à max des poids."""
    lo, hi = min(weights), max(weights)
    base = matplotlib.colormaps["YlGnBu"]
    cmap = mcolors.LinearSegmentedColormap.from_list("edges", base(np.linspace(0.3, 1.0, 256)))
    return mcolors.Normalize(vmin=lo, vmax=hi), cmap


def repel_labels(pos: Mapping[str, Tuple[float, float]], names: Sequence[str], min_dist: float = 0.16,
                 iterations: int = 60) -> Dict[str, Tuple[float, float]]:
    """Positions d'étiquettes qui évitent de se chevaucher : chaque étiquette part au-dessus de son nœud,
    puis les étiquettes trop proches se repoussent mutuellement (quelques dizaines d'itérations)."""
    lab = {n: [pos[n][0], pos[n][1] + 0.06] for n in names}
    for _ in range(iterations):
        moved = False
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                dx, dy = lab[a][0] - lab[b][0], (lab[a][1] - lab[b][1]) * 2.2     # texte plus large que haut
                d = (dx * dx + dy * dy) ** 0.5
                if d < min_dist:
                    if d < 1e-9:
                        dx, dy, d = 1e-3, 1e-3, 1.4e-3
                    push = (min_dist - d) / 2
                    ux, uy = dx / d, dy / d
                    lab[a][0] += ux * push; lab[a][1] += uy * push / 2.2
                    lab[b][0] -= ux * push; lab[b][1] -= uy * push / 2.2
                    moved = True
        if not moved:
            break
    return {n: (v[0], v[1]) for n, v in lab.items()}


# ----------------------------------------------------------------------------
def draw_network(graph: nx.Graph, pos: Mapping[str, Tuple[float, float]], profiles: Mapping[str, set],
                 path, title: str, mst_edges: Optional[Sequence[Edge]] = None,
                 color_by_component: bool = True, show_weights: str = "auto", dpi: int = 200,
                 subtitle: str = "", color_mst_by_weight: bool = False) -> None:
    """Dessine le réseau.
      mst_edges=None  -> « graphe d'origine » : toutes les arêtes du seuil, en gris ;
      mst_edges=[...] -> les arêtes de l'ACM/FCM en bleu épais (poids écrits), les autres en pointillés.
    Couleur (et forme) du nœud = composante connexe ; carré creux = nœud isolé ;
    taille du nœud = nombre de mutations de l'échantillon.
    show_weights : "all", "mst" (seulement l'ACM/FCM), "none" ou "auto" (selon le nombre d'arêtes).
    """
    components = sorted((sorted(c) for c in nx.connected_components(graph)), key=lambda c: (-len(c), c[0]))
    comp_of = {n: i for i, c in enumerate(components) for n in c}
    n_nodes = graph.number_of_nodes()
    fig, ax = plt.subplots(figsize=(11, 8.2), facecolor=BG)
    ax.set_facecolor(BG)

    mst_pairs = {frozenset((u, v)) for u, v, _ in (mst_edges or [])}
    other = [(u, v) for u, v in graph.edges() if frozenset((u, v)) not in mst_pairs]
    if mst_edges is None:
        nx.draw_networkx_edges(graph, pos, edgelist=other, edge_color="#8d8c86", width=1.0, alpha=0.6, ax=ax)
    else:
        nx.draw_networkx_edges(graph, pos, edgelist=other, style="dashed", edge_color=EDGE_GREY,
                               width=0.6, alpha=0.5, ax=ax)
        weights = [w for _, _, w in mst_edges]
        if color_mst_by_weight and weights and max(weights) > min(weights):
            norm, cmap = _edge_norm_cmap(weights)                          # clair = proche, foncé = éloigné
            nx.draw_networkx_edges(graph, pos, edgelist=[(u, v) for u, v, _ in mst_edges], width=3.2, ax=ax,
                                   edge_color=[cmap(norm(w)) for w in weights])
            bar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.025, pad=0.01)
            bar.set_label("MST / MSF edge weight (distance)", color=MUTED, fontsize=8)
            bar.ax.tick_params(colors=MUTED, labelsize=7)
        else:
            nx.draw_networkx_edges(graph, pos, edgelist=[(u, v) for u, v, _ in mst_edges], edge_color=MST_BLUE,
                                   width=2.6, ax=ax)

    sizes = {n: 250 + 25 * len(profiles.get(n, ())) for n in graph.nodes()}
    for i, members in enumerate(components):
        isolated = len(members) == 1
        color = PALETTE[i % len(PALETTE)] if color_by_component else "#e8e7e2"
        marker = "s" if isolated else (MARKERS[i % len(MARKERS)] if color_by_component else "o")
        nx.draw_networkx_nodes(graph, pos, nodelist=members, node_size=[sizes[m] for m in members],
                               node_color="white" if isolated else color, node_shape=marker,
                               edgecolors=color if color_by_component else INK,
                               linewidths=2.2 if isolated else 1.0, alpha=1.0, ax=ax)

    if n_nodes <= 40:                                       # étiquettes qui se repoussent : pas de chevauchement
        label_pos = repel_labels(pos, list(graph.nodes()))
        nx.draw_networkx_labels(graph, label_pos, font_size=8, font_color=INK, ax=ax,
                                bbox=dict(facecolor=BG, edgecolor="none", pad=0.6, alpha=0.85))
    labelled = None
    if show_weights == "auto":
        show_weights = "all" if (mst_edges is None and graph.number_of_edges() <= 25) else "mst"
    if show_weights == "all":
        labelled = {(u, v): _fmt(w) for u, v, w in graph.edges(data="weight")}
    elif show_weights == "mst" and mst_edges and n_nodes <= 40:
        labelled = {(u, v): _fmt(w) for u, v, w in mst_edges}
    if labelled:
        nx.draw_networkx_edge_labels(graph, pos, edge_labels=labelled, font_size=7,
                                     font_color=INK if mst_edges is not None else MUTED, ax=ax,
                                     bbox=dict(facecolor=BG, edgecolor="none", pad=0.4))

    handles: List[Line2D] = []
    if mst_edges is None:
        handles.append(Line2D([0], [0], color="#8d8c86", lw=1.5, label="edge (distance ≤ threshold)"))
    else:
        handles += [Line2D([0], [0], color="#2f6f6a" if color_mst_by_weight else MST_BLUE, lw=2.6,
                           label="MST / MSF edge (accepted)" + (" - colour = weight" if color_mst_by_weight else "")),
                    Line2D([0], [0], color=EDGE_GREY, lw=1, ls="--", label="other edge (rejected or not examined)")]
    if color_by_component:
        for i, members in enumerate(components[:8]):
            if len(members) > 1:
                handles.append(Line2D([0], [0], marker=MARKERS[i % len(MARKERS)], color="none", markersize=9,
                                      markerfacecolor=PALETTE[i % len(PALETTE)], markeredgecolor=PALETTE[i % len(PALETTE)],
                                      label=f"component {i + 1} ({len(members)} samples)"))
        n_iso = sum(1 for c in components if len(c) == 1)
        if n_iso:
            handles.append(Line2D([0], [0], marker="s", color="none", markersize=9, markerfacecolor="white",
                                  markeredgecolor=MUTED, markeredgewidth=2, label=f"isolated sample ({n_iso})"))
        if len(components) > 8:
            handles.append(Line2D([0], [0], color="none", label=f"... {len(components)} components in total"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, labelcolor=MUTED, fontsize=9)
    ax.set_title(title if not subtitle else f"{title}\n{subtitle}", color=INK, fontsize=12)
    ax.axis("off")
    fig.text(0.01, 0.01, "node size = number of mutations in the profile.   " + CAPTION,
             fontsize=7.5, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=BG)
    plt.close(fig)


# ----------------------------------------------------------------------------
def plot_sensitivity(table, directory, dpi: int = 200, xlabel: str = "distance threshold") -> List[Path]:
    """Figures de l'analyse de sensibilité. Retourne la liste des fichiers créés :
      threshold_vs_components.png, threshold_vs_density.png, threshold_sensitivity.png (vue d'ensemble)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    x = table["threshold"]
    n_nodes = int(table["n_nodes"].iloc[0]) if len(table) else 0
    made = []

    def single(column, ylabel, title, name, extra=None, integer=False):
        fig, ax = plt.subplots(figsize=(7.5, 4.6), facecolor=BG)
        ax.plot(x, table[column], marker="o", color=MST_BLUE, label=ylabel)
        if extra:
            ax.plot(x, table[extra[0]], marker="s", ls="--", color="#D55E00", label=extra[1])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if integer:
            ax.yaxis.get_major_locator().set_params(integer=True)
        if extra:
            ax.legend(frameon=False, labelcolor=MUTED)
        _style_axes(ax)
        fig.text(0.01, 0.005, f"n = {n_nodes} samples; each point = one threshold; graph edge if distance ≤ threshold.",
                 fontsize=7.5, color=MUTED)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        path = directory / name
        fig.savefig(path, dpi=dpi, facecolor=BG)
        plt.close(fig)
        made.append(path)

    single("n_components", "number of connected components", "Threshold vs connected components",
           "threshold_vs_components.png", extra=("n_isolated", "isolated samples"), integer=True)
    single("density", "graph density  (E / (n(n−1)/2))", "Threshold vs graph density", "threshold_vs_density.png")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), facecolor=BG)
    panels = [("n_components", "components", "Connected components"), ("density", "density", "Graph density"),
              ("average_degree", "average degree", "Average degree"),
              ("forest_total_weight", "total weight", "MST / MSF total weight")]
    for ax, (col, ylabel, title) in zip(axes.flat, panels):
        ax.plot(x, table[col], marker="o", color=MST_BLUE)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        _style_axes(ax)
    fig.suptitle("Threshold sensitivity analysis", color=INK)
    fig.text(0.01, 0.005, "The MSF weight is not comparable between thresholds with different numbers of "
             "components (a forest has fewer edges than a tree).", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    path = directory / "threshold_sensitivity.png"
    fig.savefig(path, dpi=dpi, facecolor=BG)
    plt.close(fig)
    made.append(path)
    return made


# ----------------------------------------------------------------------------
# Arbre dessiné comme un arbre, matrices de distances et de mutations
# ----------------------------------------------------------------------------
def tree_layout(nodes: Sequence[str], edges: Sequence[Edge]) -> Tuple[Dict[str, Tuple[float, float]], List[str]]:
    """Disposition en ARBRE de l'ACM / la FCM : racine en haut, un niveau par profondeur.

    - la racine de chaque arbre est son CENTRE (on retire les feuilles couche par couche jusqu'à
      ce qu'il reste 1 ou 2 nœuds) : c'est le nœud qui minimise la plus longue distance (en arêtes) ;
    - x : les feuilles sont placées de gauche à droite, un parent est au milieu de ses enfants ;
    - les arbres d'une forêt sont placés côte à côte ; les nœuds isolés sont des arbres à un nœud.
    Retourne (positions, ordre des feuilles de gauche à droite : utile pour ordonner les matrices).
    Les voisins sont stockés dans des ENSEMBLES (adjacency = {nœud : set de voisins})."""
    adj = {n: set() for n in nodes}
    for u, v, _ in edges:
        adj[u].add(v)
        adj[v].add(u)
    seen, trees = set(), []
    for n in nodes:
        if n in seen:
            continue
        comp, stack = [], [n]
        seen.add(n)
        while stack:
            x = stack.pop()
            comp.append(x)
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        trees.append(comp)
    trees.sort(key=lambda c: (-len(c), min(c)))
    pos, order, x_cursor = {}, [], 0.0
    for comp in trees:
        # centre : élagage des feuilles
        degree = {n: len(adj[n]) for n in comp}
        remaining, leaves = set(comp), [n for n in comp if degree[n] <= 1]
        while len(remaining) > 2 and leaves:
            nxt = []
            for leaf in leaves:
                remaining.discard(leaf)
                for nb in adj[leaf]:
                    if nb in remaining:
                        degree[nb] -= 1
                        if degree[nb] == 1:
                            nxt.append(nb)
            leaves = nxt
        root = min(remaining)
        # parcours en profondeur itératif : enfants triés pour un dessin déterministe
        parent, depth, children = {root: None}, {root: 0}, {}
        stack = [root]
        visit = []
        while stack:
            x = stack.pop()
            visit.append(x)
            kids = sorted(nb for nb in adj[x] if nb != parent[x])
            children[x] = kids
            for k in reversed(kids):
                parent[k], depth[k] = x, depth[x] + 1
                stack.append(k)
        xs = {}
        for x in reversed(visit):                     # enfants avant parents
            if not children[x]:
                xs[x] = x_cursor
                x_cursor += 1.0
                order.append(x)
        for x in reversed(visit):
            if children[x]:
                xs[x] = sum(xs[k] for k in children[x]) / len(children[x])
        for x in comp:
            pos[x] = (xs[x], -float(depth[x]))
        x_cursor += 0.6                                # espace entre deux arbres
    # `order` est dans l'ordre inverse de visite des feuilles : on le remet de gauche à droite
    order.sort(key=lambda n: pos[n][0])
    # on ajoute les nœuds internes à l'ordre (après leurs feuilles les plus proches) : ordre complet des nœuds
    full = sorted(nodes, key=lambda n: (pos[n][0], -pos[n][1]))
    return pos, full


def draw_mst_tree(nodes: Sequence[str], edges: Sequence[Edge], profiles: Mapping[str, set], path, title: str,
                  dpi: int = 200) -> List[str]:
    """Dessine l'ACM / la FCM comme un arbre (voir tree_layout). Les poids sont écrits sur les arêtes,
    la largeur et la couleur de l'arête dépendent du poids (fin et clair = proche). Retourne l'ordre des nœuds."""
    pos, order = tree_layout(nodes, edges)
    g = nx.Graph()
    g.add_nodes_from(nodes)
    g.add_weighted_edges_from(edges)
    comps = sorted((sorted(c) for c in nx.connected_components(g)), key=lambda c: (-len(c), c[0]))
    comp_of = {n: i for i, c in enumerate(comps) for n in c}
    ws = [w for *_, w in edges]
    norm, cmap = _edge_norm_cmap(ws) if ws and max(ws) > min(ws) else (mcolors.Normalize(0, 1), matplotlib.colormaps["YlGnBu"])
    width = max(9.0, 1.1 * (max(p[0] for p in pos.values()) + 2)) if pos else 9.0
    height = max(4.0, 1.3 * (1 + max((-p[1] for p in pos.values()), default=0)) + 1.5)
    fig, ax = plt.subplots(figsize=(min(width, 22), min(height, 14)), facecolor=BG)
    for u, v, w in edges:
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=cmap(norm(w)), lw=2 + 3 * norm(w), zorder=1,
                solid_capstyle="round")
        mx, my = (pos[u][0] + pos[v][0]) / 2, (pos[u][1] + pos[v][1]) / 2
        ax.text(mx, my, _fmt(w), fontsize=8, color=INK, ha="center", va="center", zorder=3,
                bbox=dict(facecolor=BG, edgecolor="none", pad=0.8, alpha=0.9))
    for n, (x, y) in pos.items():
        i = comp_of[n]
        isolated = len(comps[i]) == 1
        ax.scatter([x], [y], s=250 + 25 * len(profiles.get(n, ())), zorder=2, marker="s" if isolated else MARKERS[i % len(MARKERS)],
                   facecolor="white" if isolated else PALETTE[i % len(PALETTE)], edgecolor=PALETTE[i % len(PALETTE)], linewidth=2)
        is_leaf = len([1 for u, v, _ in edges if n in (u, v)]) <= 1
        label_box = dict(facecolor=BG, edgecolor="none", pad=1.0, alpha=0.9)
        if is_leaf:                                              # feuille : étiquette sous le nœud
            ax.text(x, y - 0.22, n, fontsize=8.5, color=INK, ha="center", va="top", zorder=4, bbox=label_box)
        else:                                                    # nœud interne : étiquette à droite (évite les arêtes)
            ax.text(x + 0.17, y, n, fontsize=8.5, color=INK, ha="left", va="center", zorder=4, bbox=label_box)
    if ws and max(ws) > min(ws):
        bar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.025, pad=0.01)
        bar.set_label("edge weight (distance)", color=MUTED, fontsize=8)
        bar.ax.tick_params(colors=MUTED, labelsize=7)
    ax.set_title(title, color=INK, fontsize=12)
    ax.set_xlim(-0.8, max(p[0] for p in pos.values()) + 0.8 if pos else 1)
    ax.set_ylim(min((p[1] for p in pos.values()), default=0) - 0.8, 0.6)
    ax.axis("off")
    fig.text(0.01, 0.01, "Tree layout: root = centre of each tree, depth = number of edges from the root; "
             "node size = mutations in the profile; colour/marker = component; hollow square = isolated sample.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=BG)
    plt.close(fig)
    return order


def plot_distance_heatmap(order: Sequence[str], pairs: Iterable[Edge], path, metric_label: str, dpi: int = 200) -> None:
    """Matrice des distances entre échantillons (ordre = ordre de l'arbre : les échantillons proches sont voisins).
    Montre TOUTES les distances, y compris celles qu'un seuil ou un ACM cache."""
    idx = {n: i for i, n in enumerate(order)}
    m = [[0.0] * len(order) for _ in order]
    for a, b, d in pairs:
        m[idx[a]][idx[b]] = m[idx[b]][idx[a]] = d
    n = len(order)
    fig, ax = plt.subplots(figsize=(max(6.5, 0.55 * n + 3), max(5.5, 0.5 * n + 2.5)), facecolor=BG)
    im = ax.imshow(m, cmap="magma_r", interpolation="nearest")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(order, rotation=60, ha="right", fontsize=8, color=MUTED)
    ax.set_yticklabels(order, fontsize=8, color=MUTED)
    if n <= 16:
        top = max(max(r) for r in m) or 1
        for i in range(n):
            for j in range(n):
                ax.text(j, i, _fmt(round(m[i][j], 2) if isinstance(m[i][j], float) else m[i][j]), ha="center", va="center",
                        fontsize=7, color="white" if m[i][j] > 0.55 * top else INK)
    bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    bar.set_label(f"distance ({metric_label})", color=MUTED, fontsize=9)
    bar.ax.tick_params(colors=MUTED, labelsize=7)
    ax.set_title("Pairwise distance matrix (samples ordered along the MST/MSF)", color=INK, fontsize=11)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=BG)
    plt.close(fig)


def plot_mutation_matrix(order: Sequence[str], profiles: Mapping[str, object], path, dpi: int = 200) -> None:
    """Matrice échantillons × mutations : une case colorée = la mutation est dans l'ensemble de l'échantillon.
    C'est une représentation directe des ENSEMBLES ; les colonnes sont triées par prévalence décroissante
    (mutations partagées par beaucoup d'échantillons à gauche, mutations privées à droite)."""
    counts: Dict[str, int] = {}
    for n in order:
        for mut in profiles[n]:
            counts[mut] = counts.get(mut, 0) + 1
    cols = sorted(counts, key=lambda m: (-counts[m], m))
    sets = {n: set(profiles[n]) for n in order}
    data = [[1 if mut in sets[n] else 0 for mut in cols] for n in order]
    fig, ax = plt.subplots(figsize=(min(18, max(9, 0.16 * len(cols) + 3)), max(4.5, 0.42 * len(order) + 1.8)), facecolor=BG)
    ax.imshow(data, aspect="auto", cmap=mcolors.ListedColormap(["#f1f0ec", MST_BLUE]), interpolation="nearest")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{n} ({len(sets[n])})" for n in order], fontsize=8, color=MUTED)
    if len(cols) <= 40:
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=90, fontsize=7, color=MUTED)
    else:
        ax.set_xticks([])
    ax.set_xlabel(f"{len(cols)} distinct mutations, sorted by number of samples carrying them (most shared on the left)",
                  color=MUTED, fontsize=9)
    ax.set_title("Mutation sets: which sample carries which mutation  (row label = number of mutations)", color=INK, fontsize=11)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=BG)
    plt.close(fig)
