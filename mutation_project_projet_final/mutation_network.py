"""mutation_network.py
Module principal : réseau d'échantillons génétiques et arbre couvrant minimal (Kruskal).

Idée générale
-------------
Chaque échantillon est l'ensemble de ses mutations (ex. {"A742G", "T838C"}).
La distance entre deux échantillons mesure leur différence de mutations (par défaut :
nombre de mutations présentes dans un seul des deux = différence symétrique).
On construit un graphe pondéré (nœud = échantillon, arête = similarité, poids = distance),
puis on calcule son arbre couvrant minimal (ACM) — ou sa forêt couvrante minimale (FCM)
si le graphe n'est pas connexe — avec l'algorithme de Kruskal.

Contenu
-------
  load_dataset / load_profiles : lecture ET validation du CSV
  distances                    : différence symétrique (défaut), Jaccard, Dice, Hamming
  MutationTrie                 : recherche de mutations par préfixe (Trie maison)
  SequenceGraph                : graphe pondéré (networkx.Graph) construit sous un seuil
  kruskal_forest / MSTBuilder  : Kruskal avec notre Union-Find (compteurs exacts)

Compatibilité : les noms de l'ancienne version (load_profiles, profile_distance,
hamming_distance, MutationTrie, SequenceGraph, MSTBuilder) sont conservés.
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import networkx as nx
import pandas as pd

from data_structures import BitSet, HashSet, Trie, UnionFind, Universe, popcount

log = logging.getLogger("mutation_network")

Edge = Tuple[str, str, float]
Profile = set


# ============================================================================
# 1. Chargement et validation des données
# ============================================================================
class DataValidationError(ValueError):
    """Le fichier de données est inutilisable (colonnes manquantes, aucune ligne valide, ...)."""


REQUIRED_COLUMNS = ("Sample", "Mutation", "Mutant_Fraction_Percent")
OPTIONAL_COLUMNS = ("Reference_Base", "Position", "Mutant_Base")
MUTATION_PATTERN = re.compile(r"^([ACGT])(\d+)([ACGT])$")      # ex. A742G


@dataclass
class LoadReport:
    """Ce qui s'est passé pendant le chargement : rien n'est écarté sans être compté."""
    path: str = ""
    rows_read: int = 0
    rows_kept: int = 0
    min_frequency: float = 0.0
    issues: Dict[str, int] = field(default_factory=dict)       # raison -> nombre de lignes
    examples: Dict[str, str] = field(default_factory=dict)     # raison -> 1 exemple
    samples: int = 0
    empty_samples: List[str] = field(default_factory=list)     # échantillons sans mutation retenue
    dropped_samples: List[str] = field(default_factory=list)   # échantillons retirés (option)

    def add(self, reason: str, count: int, example: str = "") -> None:
        if count:
            self.issues[reason] = self.issues.get(reason, 0) + count
            self.examples.setdefault(reason, example)

    @property
    def has_problems(self) -> bool:
        """Vrai s'il y a eu des lignes invalides (le filtre de fréquence demandé n'en fait pas partie)."""
        return any(k != "below_min_frequency" for k in self.issues)

    def summary(self) -> str:
        lines = [f"Fichier : {self.path}",
                 f"Lignes lues : {self.rows_read}, lignes retenues : {self.rows_kept}, "
                 f"échantillons : {self.samples}"]
        for reason, count in self.issues.items():
            lines.append(f"  - {reason}: {count} ligne(s)  (ex. {self.examples.get(reason, '')})")
        if self.empty_samples:
            lines.append(f"  - échantillons sans aucune mutation retenue : {', '.join(self.empty_samples)}")
        if self.dropped_samples:
            lines.append(f"  - échantillons retirés : {', '.join(self.dropped_samples)}")
        return "\n".join(lines)


def load_dataset(csv_path, min_frequency: float = 0.0, strict: bool = False,
                 keep_empty_samples: bool = True) -> Tuple[Dict[str, Profile], LoadReport]:
    """Lit et valide le CSV. Retourne ({échantillon : ensemble de mutations}, LoadReport).

    Colonnes obligatoires : Sample, Mutation, Mutant_Fraction_Percent
    (Reference_Base, Position, Mutant_Base sont optionnelles : si présentes, elles sont
    comparées à l'étiquette Mutation).

    Lignes écartées (comptées dans le rapport, jamais silencieusement) :
      valeur manquante, identifiant vide, mutation mal formée (attendu : A742G),
      fréquence non numérique / négative / > 100, doublons exacts.
    Doublon (Sample, Mutation) avec des fréquences différentes : on garde la plus élevée.
    min_frequency (%) : les mutations sous ce seuil sont ignorées ; si un échantillon n'a plus
    aucune mutation, il est CONSERVÉ avec un profil vide (keep_empty_samples=True) et signalé.
    strict=True : toute ligne invalide lève DataValidationError.
    """
    path = Path(csv_path)
    report = LoadReport(path=str(path), min_frequency=float(min_frequency))
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    if not path.is_file():
        raise DataValidationError(f"Ce chemin n'est pas un fichier : {path}")
    if not (0.0 <= float(min_frequency) <= 100.0) or math.isnan(float(min_frequency)):
        raise ValueError(f"min_frequency doit être entre 0 et 100 (reçu : {min_frequency})")

    try:
        table = pd.read_csv(path, dtype=str)
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError(f"Le fichier est vide : {path}") from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError(f"CSV illisible ({path}) : {exc}") from exc

    table.columns = [str(c).strip() for c in table.columns]
    missing_columns = [c for c in REQUIRED_COLUMNS if c not in table.columns]
    if missing_columns:
        raise DataValidationError(
            f"Colonnes obligatoires absentes : {missing_columns}. Colonnes trouvées : {list(table.columns)}")
    report.rows_read = len(table)
    if table.empty:
        raise DataValidationError("Le fichier ne contient aucune ligne de données.")

    for column in table.columns:                      # supprime les espaces autour des valeurs
        table[column] = table[column].str.strip()
    table = table.replace("", pd.NA)
    table["_line"] = range(2, len(table) + 2)         # n° de ligne dans le fichier (en-tête = ligne 1)

    def drop(mask: pd.Series, reason: str) -> None:
        """Retire les lignes `mask` et les compte dans le rapport."""
        nonlocal table
        if mask.any():
            first = table[mask].iloc[0]
            report.add(reason, int(mask.sum()), f"ligne {first['_line']}")
            table = table[~mask]

    # -- identifiants d'échantillon : on retient tous ceux qui sont valides, même si leurs lignes
    #    sont rejetées ensuite (ils auront alors un profil vide, signalé).
    drop(table["Sample"].isna(), "missing_or_invalid_sample_id")
    known_samples = sorted(set(table["Sample"]))
    # -- valeurs manquantes
    drop(table["Mutation"].isna() | table["Mutant_Fraction_Percent"].isna(), "missing_value")
    # -- format de la mutation (A742G) et base de référence différente de la base mutée
    def valid_label(label: str) -> bool:
        m = MUTATION_PATTERN.match(label)
        return bool(m) and m.group(1) != m.group(3)
    drop(~table["Mutation"].map(valid_label).astype(bool), "invalid_mutation_format")
    # -- fréquences
    freq = pd.to_numeric(table["Mutant_Fraction_Percent"], errors="coerce")
    table = table.assign(freq=freq)
    drop(table["freq"].isna() | table["freq"].map(lambda x: not math.isfinite(x)), "invalid_frequency")
    drop(table["freq"] < 0, "negative_frequency")
    drop(table["freq"] > 100, "frequency_above_100")
    # -- cohérence avec les colonnes optionnelles (avertissement : la ligne est conservée)
    if all(c in table.columns for c in OPTIONAL_COLUMNS):
        expected = table["Reference_Base"] + table["Position"] + table["Mutant_Base"]
        mismatch = expected.notna() & (expected != table["Mutation"])
        if mismatch.any():
            report.add("label_differs_from_columns", int(mismatch.sum()),
                       f"ligne {table[mismatch].iloc[0]['_line']}")
    # -- doublons
    dup_cols = [c for c in table.columns if c not in ("_line",)]
    exact = table.duplicated(subset=dup_cols, keep="first")
    drop(exact, "exact_duplicate_row")
    conflict = table.duplicated(subset=["Sample", "Mutation"], keep=False)
    if conflict.any():
        ordered = table.sort_values("freq", ascending=False, kind="stable")
        keep_idx = ordered.drop_duplicates(subset=["Sample", "Mutation"], keep="first").index
        n_removed = int(len(table) - len(keep_idx))
        first = table[conflict].iloc[0]
        report.add("conflicting_duplicate_kept_max_frequency", n_removed, f"ligne {first['_line']}")
        table = table.loc[table.index.isin(keep_idx)]

    if strict and report.has_problems:
        raise DataValidationError("Données invalides (mode strict) :\n" + report.summary())
    if table.empty:
        raise DataValidationError("Aucune ligne valide dans le fichier.\n" + report.summary())

    # -- filtre de fréquence demandé par l'utilisateur
    below = table["freq"] < float(min_frequency)
    report.add("below_min_frequency", int(below.sum()), f"seuil {min_frequency}%")
    table = table[~below]
    report.rows_kept = len(table)

    profiles: Dict[str, Profile] = {name: set() for name in known_samples}
    for sample, mutation in zip(table["Sample"], table["Mutation"]):
        profiles[sample].add(mutation)
    report.empty_samples = [s for s, p in profiles.items() if not p]
    if report.empty_samples and not keep_empty_samples:
        for s in report.empty_samples:
            del profiles[s]
        report.dropped_samples = list(report.empty_samples)
    report.samples = len(profiles)

    if report.has_problems:
        log.warning("Problèmes de données détectés :\n%s", report.summary())
    elif report.empty_samples:
        log.warning("Échantillons sans mutation après filtrage : %s", ", ".join(report.empty_samples))
    return profiles, report


def load_profiles(csv_path, min_frequency: float = 0.0, keep_empty_samples: bool = True) -> Dict[str, Profile]:
    """Version compatible avec l'ancien code : retourne seulement {échantillon : mutations}.

    Différence avec l'ancienne version : un échantillon dont toutes les mutations sont sous
    min_frequency n'est plus supprimé en silence (il reste avec un profil vide, et un avertissement
    est émis). Passer keep_empty_samples=False pour retrouver l'ancien comportement.
    """
    return load_dataset(csv_path, min_frequency, keep_empty_samples=keep_empty_samples)[0]


# ============================================================================
# 2. Distances
# ============================================================================
SET_TYPES = (set, frozenset, HashSet, BitSet)


def _check_sets(a, b) -> None:
    """Accepte set/frozenset, HashSet ou BitSet (les deux profils doivent être du même type)."""
    for x in (a, b):
        if not isinstance(x, SET_TYPES):
            raise TypeError(f"un profil doit être un set, frozenset, HashSet ou BitSet (reçu : {type(x).__name__})")
    py = (set, frozenset)
    if not (isinstance(a, py) and isinstance(b, py)) and type(a) is not type(b):
        raise TypeError(f"types de profils différents : {type(a).__name__} et {type(b).__name__}")
    if isinstance(a, BitSet) and a.universe is not b.universe:
        raise ValueError("les deux BitSet n'ont pas le même Universe")


def symmetric_difference_distance(profile_a, profile_b) -> int:
    """d(A,B) = |A Δ B| : nombre de mutations présentes dans un seul des deux profils.
    DISTANCE PAR DÉFAUT du projet. C'est une vraie métrique. Complexité O(|A| + |B|)
    (ou O(u/64) pour des BitSet, u = nombre de mutations possibles).
    Limite : elle est ≥ ||A|−|B|| : un profil très pauvre est « proche » de tous les autres."""
    _check_sets(profile_a, profile_b)
    if isinstance(profile_a, BitSet):                       # voie rapide : un XOR et un popcount
        return popcount(profile_a.mask ^ profile_b.mask)
    return len(profile_a ^ profile_b)


profile_distance = symmetric_difference_distance      # nom historique conservé


def _inter_union(a, b) -> Tuple[int, int]:
    """(|A ∩ B|, |A ∪ B|) pour n'importe quel type d'ensemble."""
    if isinstance(a, BitSet):
        return popcount(a.mask & b.mask), popcount(a.mask | b.mask)
    inter = len(a & b)
    return inter, len(a) + len(b) - inter                   # |A ∪ B| = |A| + |B| − |A ∩ B|


def jaccard_distance(profile_a, profile_b) -> float:
    """d(A,B) = 1 − |A ∩ B| / |A ∪ B|, dans [0, 1]. Deux profils vides : d = 0 (identiques).
    C'est une métrique ; elle est normalisée par la taille de l'union, donc moins sensible
    à la taille des profils que la différence symétrique."""
    _check_sets(profile_a, profile_b)
    inter, union = _inter_union(profile_a, profile_b)
    if union == 0:
        return 0.0
    return 1.0 - inter / union


def dice_distance(profile_a, profile_b) -> float:
    """d(A,B) = 1 − 2|A ∩ B| / (|A| + |B|), dans [0, 1] (distance de Sørensen–Dice).
    Deux profils vides : d = 0. ATTENTION : ce n'est pas une métrique (l'inégalité triangulaire
    peut être violée) ; elle reste utilisable pour pondérer des arêtes et calculer un ACM."""
    _check_sets(profile_a, profile_b)
    total = len(profile_a) + len(profile_b)
    if total == 0:
        return 0.0
    inter, _ = _inter_union(profile_a, profile_b)
    return 1.0 - 2 * inter / total


def hamming_distance(seq_a, seq_b) -> int:
    """Données synthétiques : nombre de positions où deux séquences de MÊME longueur diffèrent."""
    if len(seq_a) != len(seq_b):
        raise ValueError(f"Hamming : longueurs différentes ({len(seq_a)} et {len(seq_b)})")
    return sum(1 for a, b in zip(seq_a, seq_b) if a != b)


DISTANCES: Dict[str, Callable] = {
    "symmetric_difference": symmetric_difference_distance,
    "jaccard": jaccard_distance,
    "dice": dice_distance,
}
DEFAULT_THRESHOLDS = {"symmetric_difference": 60.0, "jaccard": 1.0, "dice": 1.0}   # 60 = valeur d'origine


def get_distance(name: str) -> Callable:
    try:
        return DISTANCES[name]
    except KeyError:
        raise ValueError(f"Distance inconnue : {name!r}. Choix : {sorted(DISTANCES)}") from None


def compute_pairwise_distances(items: Mapping[str, object], distance_function: Callable) -> List[Edge]:
    """Distances de toutes les paires (i < j) : liste de (nom_i, nom_j, d).
    O(n² · coût de la distance). À calculer UNE fois puis réutiliser pour plusieurs seuils."""
    names = list(items)
    pairs = []
    for a, b in combinations(names, 2):
        d = distance_function(items[a], items[b])
        if d is None or math.isnan(d) or d < 0:
            raise ValueError(f"distance invalide entre {a} et {b} : {d!r}")
        pairs.append((a, b, d))
    return pairs


SET_IMPLEMENTATIONS = ("set", "hashset", "bitset")


def convert_profiles(profiles: Mapping[str, Iterable[str]], kind: str = "set") -> Dict[str, object]:
    """Convertit {échantillon : mutations} vers l'implémentation d'ensemble choisie :
      "set"     : set Python (défaut, comme avant)
      "hashset" : notre table de hachage (data_structures.HashSet)
      "bitset"  : un entier-masque par échantillon (data_structures.BitSet) ; l'Universe (liste de toutes
                  les mutations) est construit une seule fois, O(total des mutations).
    Les distances et donc les graphes / ACM obtenus sont IDENTIQUES quelle que soit l'implémentation."""
    if kind == "set":
        return {name: set(items) for name, items in profiles.items()}
    if kind == "hashset":
        return {name: HashSet(items) for name, items in profiles.items()}
    if kind == "bitset":
        universe = Universe.from_profiles(profiles)
        return {name: universe.encode(items) for name, items in profiles.items()}
    raise ValueError(f"implémentation inconnue : {kind!r}. Choix : {SET_IMPLEMENTATIONS}")


# ============================================================================
# 3. Trie des mutations
# ============================================================================
class MutationTrie:
    """Index des mutations : étiquette (A742G) -> échantillons qui la portent.

    Deux Tries :
      - par ÉTIQUETTE  : « T91 » trouve T911C, T913C ...  (préfixe de l'étiquette complète)
      - par POSITION   : « 91 » trouve les mutations dont la position commence par 91
                         (clé interne « position:étiquette », car l'étiquette commence par la base).
    """

    def __init__(self, profiles: Mapping[str, Iterable[str]]) -> None:
        self.by_label = Trie()
        self.by_position = Trie()
        for sample, mutations in profiles.items():
            for mutation in mutations:
                self.add(mutation, sample)

    def add(self, mutation: str, sample: str) -> None:
        self.by_label.insert(mutation, sample)
        m = MUTATION_PATTERN.match(mutation)
        if m:
            self.by_position.insert(f"{m.group(2)}:{mutation}", sample)

    def __len__(self) -> int:
        return len(self.by_label)

    def search(self, prefix: str = "") -> Dict[str, set]:
        """{mutation : échantillons} pour les étiquettes commençant par `prefix` ('' = tout)."""
        return self.by_label.search(prefix)

    def count(self, prefix: str = "") -> int:
        """Nombre de mutations distinctes dont l'étiquette commence par `prefix`."""
        return self.by_label.count_prefix(prefix)

    def contains(self, mutation: str) -> bool:
        return self.by_label.contains(mutation)

    def samples_with(self, mutation: str) -> set:
        """Échantillons portant exactement cette mutation."""
        return self.by_label.get(mutation)

    def search_position(self, position_prefix: str) -> Dict[str, set]:
        """{mutation : échantillons} pour les mutations dont la position commence par `position_prefix`."""
        found = self.by_position.search(position_prefix)
        return {key.split(":", 1)[1]: samples for key, samples in found.items()}


# ============================================================================
# 4. Graphe
# ============================================================================
class SequenceGraph:
    """Graphe pondéré non orienté : nœud = échantillon, arête = relation de similarité.

    Garanties : pas de boucle (u,u), pas d'arête en double (on garde le poids le plus petit),
    les nœuds sans arête sont conservés, graphe vide et graphe à un nœud acceptés.
    """

    def __init__(self) -> None:
        self.graph = nx.Graph()
        self.index: Dict[str, object] = {}       # table de hachage : nom -> données de l'échantillon
        self.node_order: Dict[str, int] = {}     # nom -> position (départage déterministe des égalités)
        self.self_loops_skipped = 0
        self.duplicate_edges = 0

    def reset(self) -> None:
        """Remet le graphe à zéro (appelé à chaque reconstruction)."""
        self.graph = nx.Graph()
        self.index = {}
        self.node_order = {}
        self.self_loops_skipped = 0
        self.duplicate_edges = 0

    def add_sample(self, name: str, data: object = None) -> None:
        if name not in self.node_order:
            self.node_order[name] = len(self.node_order)
            self.graph.add_node(name)
        if data is not None or name not in self.index:
            self.index[name] = data

    def add_edge(self, u: str, v: str, weight: float) -> bool:
        """Ajoute l'arête (u, v). Retourne True si une nouvelle arête a été créée.
        Boucle -> ignorée ; doublon -> on garde le plus petit poids ; poids négatif/NaN -> erreur."""
        if u not in self.node_order or v not in self.node_order:
            raise KeyError(f"nœud inconnu dans l'arête ({u!r}, {v!r})")
        if weight is None or isinstance(weight, bool) or math.isnan(weight) or weight < 0:
            raise ValueError(f"poids invalide : {weight!r} (doit être un nombre ≥ 0)")
        if u == v:
            self.self_loops_skipped += 1
            return False
        if self.graph.has_edge(u, v):
            self.duplicate_edges += 1
            if weight < self.graph[u][v]["weight"]:
                self.graph[u][v]["weight"] = weight
            return False
        self.graph.add_edge(u, v, weight=weight)
        return True

    def build_graph(self, items: Mapping[str, object], distance_function: Callable, threshold: float) -> None:
        """Reconstruit le graphe : arête entre deux échantillons si distance <= threshold.
        Complexité O(n² · L) : n(n−1)/2 distances."""
        self._check_threshold(threshold)
        pairs = compute_pairwise_distances(items, distance_function)
        self.build_from_pairs(items, pairs, threshold)

    def build_from_pairs(self, items: Mapping[str, object], pairs: Iterable[Edge], threshold: float) -> None:
        """Comme build_graph, mais avec des distances DÉJÀ calculées : O(n + P) au lieu de O(n²·L)."""
        self._check_threshold(threshold)
        self.reset()
        for name, data in items.items():
            self.add_sample(name, data)
        limit = threshold + 1e-12                # tolère les erreurs d'arrondi des distances flottantes
        for a, b, d in pairs:
            if d <= limit:
                self.add_edge(a, b, d)

    @staticmethod
    def _check_threshold(threshold: float) -> None:
        if threshold is None or isinstance(threshold, bool) or math.isnan(threshold) or threshold < 0:
            raise ValueError(f"seuil invalide : {threshold!r} (nombre ≥ 0 attendu)")

    def get_edges(self) -> List[Edge]:
        """Liste des arêtes (u, v, poids)."""
        return list(self.graph.edges(data="weight"))


# ============================================================================
# 5. Kruskal
# ============================================================================
@dataclass
class KruskalResult:
    """Résultat complet d'une exécution de Kruskal."""
    mst: List[Edge]                  # arêtes acceptées (arbre ou forêt)
    rejected: List[Edge]             # arêtes examinées et rejetées (cycle)
    n_nodes: int
    n_edges: int                     # arêtes du graphe d'entrée
    edges_examined: int
    n_components: int
    uf_stats: Dict[str, int]

    @property
    def total_weight(self):
        return sum(w for _, _, w in self.mst)

    @property
    def is_tree(self) -> bool:
        """ACM (graphe connexe, ≥ 1 nœud) ou FCM (graphe non connexe)."""
        return self.n_nodes > 0 and self.n_components == 1

    @property
    def kind(self) -> str:
        return "MST" if self.is_tree else "MSF"

    @property
    def edges_unexamined(self) -> int:
        return self.n_edges - self.edges_examined


def kruskal_forest(nodes: Sequence[str], edges: Iterable[Edge], union_by: str = "rank",
                   path_compression: bool = True, verbose: bool = False) -> KruskalResult:
    """Kruskal sur une liste de nœuds et d'arêtes (u, v, poids).

    1. trier les arêtes par (poids, rang de u, rang de v) : ordre DÉTERMINISTE en cas d'égalité ;
    2. pour chaque arête, uf.union(u, v) : si les deux extrémités sont déjà dans le même ensemble,
       l'arête créerait un cycle -> rejetée ; sinon les ensembles fusionnent -> arête acceptée ;
    3. arrêt anticipé dès que n − 1 arêtes sont acceptées.
    Graphe non connexe -> forêt de n − k arêtes (k composantes). Graphe vide / 1 nœud : résultat vide.
    Complexité : tri O(E log E) + au plus E unions O(α(n)) chacune => O(E log E).
    """
    order = {name: i for i, name in enumerate(nodes)}
    if len(order) != len(nodes):
        raise ValueError("noms de nœuds en double")
    decorated = []                       # (poids, rang min, rang max, u, v) : tri en C, ordre déterministe
    for u, v, w in edges:
        if u not in order or v not in order:
            raise ValueError(f"arête ({u!r}, {v!r}) : nœud absent de la liste des nœuds")
        if w is None or math.isnan(w):
            raise ValueError(f"arête ({u!r}, {v!r}) : poids NaN")
        i, j = order[u], order[v]
        decorated.append((w, i, j, u, v) if i <= j else (w, j, i, u, v))
    decorated.sort()
    clean: List[Edge] = [(u, v, w) for w, _, _, u, v in decorated]

    uf = UnionFind(nodes, union_by=union_by, path_compression=path_compression)
    n = len(nodes)
    mst: List[Edge] = []
    rejected: List[Edge] = []
    examined = 0
    if verbose:
        print(f"Sorting {len(clean)} edges...")
    for step, (u, v, w) in enumerate(clean, start=1):
        if len(mst) == n - 1:                    # arbre complet : inutile de continuer
            break
        examined += 1
        if uf.union(u, v):
            mst.append((u, v, w))
            decision = "accepted"
        else:
            rejected.append((u, v, w))
            decision = "rejected (cycle)"
        if verbose:
            print(f"[{step}] {u}-{v} (w={w}) -> {decision}")
        if len(mst) == n - 1 and verbose and step < len(clean):
            print(f"Stop: {n - 1} edges = n-1, the remaining {len(clean) - step} edges are not examined.")
    result = KruskalResult(mst=mst, rejected=rejected, n_nodes=n, n_edges=len(clean),
                           edges_examined=examined, n_components=uf.n_sets, uf_stats=uf.stats())
    if verbose:
        total = result.total_weight
        if result.is_tree:
            print(f"MST complete: {len(mst)} edges, total weight = {total}")
        elif n > 0:
            print(f"Minimum spanning FOREST: {len(mst)} edges, total weight = {total}, "
                  f"{result.n_components} components (graph not connected)")
        else:
            print("Empty graph: nothing to compute.")
    return result


class MSTBuilder:
    """Construit l'ACM / la FCM d'un SequenceGraph (même interface que l'ancienne version).

    Après kruskal(), les compteurs EXACTS sont disponibles :
      find_calls, union_calls, successful_unions, failed_unions, edges_examined
    et `self.result` contient le KruskalResult complet.
    """

    def __init__(self, sequence_graph: SequenceGraph, union_by: str = "rank",
                 path_compression: bool = True) -> None:
        self.sequence_graph = sequence_graph
        self.graph = sequence_graph.graph
        self.union_by = union_by
        self.path_compression = path_compression
        self.result: Optional[KruskalResult] = None
        self.find_calls = self.union_calls = 0
        self.successful_unions = self.failed_unions = self.edges_examined = 0

    def kruskal(self, verbose: bool = False) -> Tuple[List[Edge], List[Edge]]:
        """Retourne (arêtes_de_l_ACM_ou_FCM, arêtes_rejetées), chacune = liste de (u, v, poids)."""
        nodes = list(self.sequence_graph.node_order) or list(self.graph.nodes)
        self.result = kruskal_forest(nodes, self.graph.edges(data="weight"), self.union_by,
                                     self.path_compression, verbose)
        stats = self.result.uf_stats
        self.find_calls = stats["find_calls"]
        self.union_calls = stats["union_calls"]
        self.successful_unions = stats["successful_unions"]
        self.failed_unions = stats["failed_unions"]
        self.edges_examined = self.result.edges_examined
        return self.result.mst, self.result.rejected
