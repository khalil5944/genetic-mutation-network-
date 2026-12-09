"""data_structures.py
Structures de données écrites « à la main » pour le projet (version pédagogique).

  - UnionFind : ensembles disjoints, avec compression de chemins et union par rang / taille,
                et des compteurs d'opérations EXACTS (chaque appel est réellement compté).
  - Trie      : arbre de préfixes (clé texte -> ensemble de valeurs).

Ces classes n'ont aucune dépendance externe.
"""
from __future__ import annotations

from typing import Dict, Hashable, Iterable, List, Optional, Set


# ============================================================================
# Union-Find
# ============================================================================
class UnionFind:
    """Union-Find (ensembles disjoints).

    Chaque élément pointe vers un « parent » ; la racine pointe vers elle-même.
    Deux éléments sont dans le même ensemble <=> ils ont la même racine.

    Options (utiles pour comparer les stratégies dans le benchmark) :
      union_by = "rank"  : le arbre de plus petit rang est rattaché sous l'autre (défaut)
                 "size"  : le plus petit ensemble est rattaché sous le plus grand
                 "none"  : on rattache toujours la 2e racine sous la 1re (naïf)
      path_compression   : True => après un find, tous les nœuds du chemin pointent vers la racine

    Compteurs (tous exacts) :
      find_calls         nombre d'appels à find (y compris ceux faits par union)
      union_calls        nombre d'appels à union
      successful_unions  unions ayant fusionné deux ensembles différents
      failed_unions      unions entre deux éléments déjà dans le même ensemble
      parent_steps       nombre de pointeurs « parent » suivis au total (coût réel des find)
    """

    def __init__(self, items: Iterable[Hashable] = (), union_by: str = "rank",
                 path_compression: bool = True) -> None:
        if union_by not in ("rank", "size", "none"):
            raise ValueError(f"union_by doit valoir 'rank', 'size' ou 'none' (reçu : {union_by!r})")
        self.union_by = union_by
        self.path_compression = path_compression
        self.parent: Dict[Hashable, Hashable] = {}
        self.rank: Dict[Hashable, int] = {}       # rang (borne sur la hauteur) de chaque racine
        self.size: Dict[Hashable, int] = {}       # taille de l'ensemble de chaque racine
        self.n_sets = 0
        self.reset_counters()
        for item in items:
            self.add(item)

    def reset_counters(self) -> None:
        self.find_calls = 0
        self.union_calls = 0
        self.successful_unions = 0
        self.failed_unions = 0
        self.parent_steps = 0

    # ------------------------------------------------------------------ éléments
    def add(self, item: Hashable) -> None:
        """Crée l'ensemble singleton {item} (sans effet si l'élément existe déjà)."""
        if item not in self.parent:
            self.parent[item] = item
            self.rank[item] = 0
            self.size[item] = 1
            self.n_sets += 1

    def __contains__(self, item: Hashable) -> bool:
        return item in self.parent

    def __len__(self) -> int:
        """Nombre d'éléments (pas d'ensembles)."""
        return len(self.parent)

    # ------------------------------------------------------------------ find
    def find(self, item: Hashable) -> Hashable:
        """Retourne la racine de l'ensemble de `item` (avec compression de chemin si activée)."""
        if item not in self.parent:
            raise KeyError(f"élément inconnu : {item!r}")
        self.find_calls += 1
        # 1re passe : on remonte jusqu'à la racine
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
            self.parent_steps += 1
        # 2e passe : compression de chemin (tous les nœuds du chemin pointent vers la racine)
        if self.path_compression:
            while self.parent[item] != root:
                self.parent[item], item = root, self.parent[item]
        return root

    def connected(self, a: Hashable, b: Hashable) -> bool:
        """Vrai si a et b sont dans le même ensemble."""
        return self.find(a) == self.find(b)

    # ------------------------------------------------------------------ union
    def union(self, a: Hashable, b: Hashable) -> bool:
        """Fusionne les ensembles de a et b. Retourne True si une fusion a eu lieu,
        False si a et b étaient déjà dans le même ensemble (l'arête créerait un cycle)."""
        self.union_calls += 1
        root_a, root_b = self.find(a), self.find(b)      # 2 appels à find, comptés
        if root_a == root_b:
            self.failed_unions += 1
            return False
        # on choisit quelle racine devient le parent de l'autre
        if self.union_by == "rank":
            if self.rank[root_a] < self.rank[root_b]:
                root_a, root_b = root_b, root_a
            if self.rank[root_a] == self.rank[root_b]:
                self.rank[root_a] += 1
        elif self.union_by == "size":
            if self.size[root_a] < self.size[root_b]:
                root_a, root_b = root_b, root_a
        # union_by == "none" : root_b est toujours rattachée sous root_a
        self.parent[root_b] = root_a
        self.size[root_a] += self.size[root_b]
        self.n_sets -= 1
        self.successful_unions += 1
        return True

    # ------------------------------------------------------------------ utilitaires
    def sets(self) -> List[List[Hashable]]:
        """Liste des ensembles (chacun trié par ordre d'insertion). N'incrémente pas les compteurs."""
        groups: Dict[Hashable, List[Hashable]] = {}
        for item in self.parent:
            root = item
            while self.parent[root] != root:
                root = self.parent[root]
            groups.setdefault(root, []).append(item)
        return list(groups.values())

    def height(self, item: Hashable) -> int:
        """Distance de `item` à sa racine (sans compression, sans compteur) : pour les tests/démos."""
        steps, node = 0, item
        while self.parent[node] != node:
            node = self.parent[node]
            steps += 1
        return steps

    def stats(self) -> Dict[str, int]:
        return {"find_calls": self.find_calls, "union_calls": self.union_calls,
                "successful_unions": self.successful_unions,
                "failed_unions": self.failed_unions, "parent_steps": self.parent_steps}


# ============================================================================
# Trie
# ============================================================================
class _TrieNode:
    __slots__ = ("children", "is_key", "values", "n_keys")

    def __init__(self) -> None:
        self.children: Dict[str, "_TrieNode"] = {}
        self.is_key = False            # une clé se termine-t-elle ici ?
        self.values: Set = set()       # valeurs associées à la clé (ex. échantillons)
        self.n_keys = 0                # nombre de clés distinctes dans ce sous-arbre


class Trie:
    """Trie (arbre de préfixes) : clé texte -> ensemble de valeurs.

    insert / contains / get : O(m)  (m = longueur de la clé, indépendant du nombre de clés)
    count_prefix            : O(p)  (p = longueur du préfixe) grâce au compteur n_keys de chaque nœud
    keys_with_prefix        : O(p + S) (S = taille de la sortie, y compris les clés renvoyées)
    Espace : O(total des caractères des clés distinctes) dans le pire cas.
    """

    def __init__(self) -> None:
        self.root = _TrieNode()

    def __len__(self) -> int:
        """Nombre de clés distinctes."""
        return self.root.n_keys

    def insert(self, key: str, value=None) -> bool:
        """Insère `key` (et mémorise `value` si fourni). Retourne True si la clé est nouvelle.
        Insérer deux fois la même clé ne la compte qu'une fois (les valeurs s'ajoutent)."""
        if not isinstance(key, str):
            raise TypeError(f"la clé doit être une chaîne (reçu : {type(key).__name__})")
        if key == "":
            raise ValueError("la clé vide n'est pas autorisée")
        # d'abord on descend sans modifier, pour savoir si la clé existe déjà
        is_new = not self.contains(key)
        node = self.root
        if is_new:
            node.n_keys += 1
        for char in key:
            node = node.children.setdefault(char, _TrieNode())
            if is_new:
                node.n_keys += 1
        node.is_key = True
        if value is not None:
            node.values.add(value)
        return is_new

    def _find_node(self, prefix: str) -> Optional[_TrieNode]:
        node = self.root
        for char in prefix:
            node = node.children.get(char)
            if node is None:
                return None
        return node

    def contains(self, key: str) -> bool:
        """Recherche exacte."""
        node = self._find_node(key) if key else None
        return node is not None and node.is_key

    def get(self, key: str) -> Set:
        """Valeurs associées à `key` (ensemble vide si la clé est absente)."""
        node = self._find_node(key) if key else None
        return set(node.values) if node is not None and node.is_key else set()

    def count_prefix(self, prefix: str = "") -> int:
        """Nombre de clés commençant par `prefix` ('' = toutes). O(len(prefix))."""
        node = self._find_node(prefix)
        return node.n_keys if node is not None else 0

    def keys_with_prefix(self, prefix: str = "") -> List[str]:
        """Clés commençant par `prefix`, triées par ordre alphabétique ('' = toutes)."""
        start = self._find_node(prefix)
        if start is None:
            return []
        found: List[str] = []
        stack = [(start, prefix)]                 # parcours en profondeur itératif
        while stack:
            node, text = stack.pop()
            if node.is_key:
                found.append(text)
            for char, child in node.children.items():
                stack.append((child, text + char))
        return sorted(found)

    def search(self, prefix: str = "") -> Dict[str, Set]:
        """{clé : valeurs} pour toutes les clés commençant par `prefix`."""
        return {key: self.get(key) for key in self.keys_with_prefix(prefix)}


# ============================================================================
# Ensembles (sets) écrits à la main
# ============================================================================
class HashSet:
    """Ensemble implémenté avec une TABLE DE HACHAGE à chaînage séparé (comme `set`, en plus simple).

    Principe : `hash(x) % nb_seaux` donne le numéro du seau ; chaque seau est une petite liste.
      add / contains / discard : O(1) en moyenne (O(n) si tout tombe dans un seul seau, très improbable)
      le tableau double de taille quand le facteur de charge (éléments / seaux) dépasse 0.75 :
      le coût du redimensionnement est amorti (O(1) amorti par insertion)
      union O(|A|+|B|) · intersection O(min(|A|,|B|)) (on parcourt le plus petit) · différence O(|A|)
    Compteurs de démonstration : `resizes` (redimensionnements) et `comparisons` (égalités testées).
    Les éléments doivent être « hashables » (str, int, tuple...).
    """
    MAX_LOAD = 0.75

    def __init__(self, items: Iterable[Hashable] = (), buckets: int = 8) -> None:
        if buckets < 1:
            raise ValueError("buckets doit être ≥ 1")
        self._buckets: List[List[Hashable]] = [[] for _ in range(buckets)]
        self._size = 0
        self.resizes = 0
        self.comparisons = 0
        for item in items:
            self.add(item)

    # -- opérations de base --------------------------------------------------
    def _bucket(self, item: Hashable) -> List[Hashable]:
        return self._buckets[hash(item) % len(self._buckets)]

    def add(self, item: Hashable) -> bool:
        """Ajoute `item`. Retourne True s'il était absent (False = doublon ignoré)."""
        bucket = self._bucket(item)
        for existing in bucket:
            self.comparisons += 1
            if existing == item:
                return False
        bucket.append(item)
        self._size += 1
        if self._size / len(self._buckets) > self.MAX_LOAD:
            self._resize(2 * len(self._buckets))
        return True

    def _resize(self, new_count: int) -> None:
        old = self._buckets
        self._buckets = [[] for _ in range(new_count)]
        for bucket in old:
            for item in bucket:
                self._buckets[hash(item) % new_count].append(item)
        self.resizes += 1

    def __contains__(self, item: Hashable) -> bool:
        try:
            bucket = self._bucket(item)
        except TypeError:                       # objet non hashable : il ne peut pas être dans l'ensemble
            return False
        for existing in bucket:
            self.comparisons += 1
            if existing == item:
                return True
        return False

    def discard(self, item: Hashable) -> bool:
        """Retire `item` s'il est présent (sans erreur sinon). Retourne True si retiré."""
        bucket = self._bucket(item)
        for i, existing in enumerate(bucket):
            if existing == item:
                del bucket[i]
                self._size -= 1
                return True
        return False

    def remove(self, item: Hashable) -> None:
        if not self.discard(item):
            raise KeyError(item)

    def __len__(self) -> int:
        return self._size

    def __iter__(self):
        for bucket in self._buckets:
            yield from bucket

    def copy(self) -> "HashSet":
        return HashSet(self, buckets=len(self._buckets))

    @property
    def load_factor(self) -> float:
        return self._size / len(self._buckets)

    @property
    def n_buckets(self) -> int:
        return len(self._buckets)

    def sorted(self) -> list:
        """Éléments triés (l'ordre d'itération de la table de hachage n'est pas significatif)."""
        return sorted(self)

    # -- algèbre des ensembles -------------------------------------------------
    @staticmethod
    def _as_hashset(other) -> "HashSet":
        if isinstance(other, HashSet):
            return other
        if isinstance(other, (set, frozenset)):
            return HashSet(other)
        raise TypeError(f"HashSet attend un HashSet/set/frozenset (reçu : {type(other).__name__})")

    def union(self, other) -> "HashSet":
        result = self.copy()
        for item in self._as_hashset(other):
            result.add(item)
        return result

    def intersection(self, other) -> "HashSet":
        other = self._as_hashset(other)
        small, big = (self, other) if len(self) <= len(other) else (other, self)
        return HashSet((x for x in small if x in big))     # on parcourt le plus petit

    def difference(self, other) -> "HashSet":
        other = self._as_hashset(other)
        return HashSet((x for x in self if x not in other))

    def symmetric_difference(self, other) -> "HashSet":
        other = self._as_hashset(other)
        return HashSet([x for x in self if x not in other] + [x for x in other if x not in self])

    def issubset(self, other) -> bool:
        other = self._as_hashset(other)
        return len(self) <= len(other) and all(x in other for x in self)

    def isdisjoint(self, other) -> bool:
        other = self._as_hashset(other)
        small, big = (self, other) if len(self) <= len(other) else (other, self)
        return not any(x in big for x in small)

    __or__ = union
    __and__ = intersection
    __sub__ = difference
    __xor__ = symmetric_difference
    __le__ = issubset

    def __eq__(self, other) -> bool:
        if isinstance(other, (set, frozenset)):
            other = HashSet(other)
        if not isinstance(other, HashSet):
            return NotImplemented
        return len(self) == len(other) and all(x in other for x in self)

    __hash__ = None                                         # ensemble mutable : non hashable

    def __repr__(self) -> str:
        return "HashSet({" + ", ".join(repr(x) for x in self.sorted_safe()) + "})"

    def sorted_safe(self) -> list:
        try:
            return self.sorted()
        except TypeError:
            return list(self)


def popcount(x: int) -> int:
    """Nombre de bits à 1 de l'entier x (cardinal d'un ensemble codé en bits)."""
    return x.bit_count() if hasattr(x, "bit_count") else bin(x).count("1")      # bit_count : Python ≥ 3.10


class Universe:
    """Dictionnaire des éléments possibles : étiquette -> numéro de bit.

    Un BitSet est défini RELATIVEMENT à un Universe : le bit i vaut 1 si l'élément numéro i est présent.
    L'univers est figé à la création (ordre alphabétique, donc déterministe)."""

    def __init__(self, labels: Iterable[str]) -> None:
        self.labels: List[str] = sorted(set(labels))
        self.index: Dict[str, int] = {label: i for i, label in enumerate(self.labels)}

    @classmethod
    def from_profiles(cls, profiles: Dict[str, Iterable[str]]) -> "Universe":
        return cls(label for items in profiles.values() for label in items)

    def __len__(self) -> int:
        return len(self.labels)

    def encode(self, items: Iterable[str]) -> "BitSet":
        mask = 0
        for item in items:
            if item not in self.index:
                raise KeyError(f"élément absent de l'univers : {item!r}")
            mask |= 1 << self.index[item]
        return BitSet(self, mask)

    def full(self) -> "BitSet":
        return BitSet(self, (1 << len(self.labels)) - 1)


class BitSet:
    """Ensemble d'éléments d'un Universe, stocké dans UN SEUL entier Python (« masque de bits »).

    Les opérations sur les ensembles deviennent des opérations sur les bits, faites par blocs de 64 bits :
      union A|B -> a | b      intersection A&B -> a & b      différence A−B -> a & ~b
      différence symétrique A^B -> a ^ b      cardinal |A| -> popcount(a)
    Pour u éléments possibles, chaque opération coûte O(u/64) mots machine, indépendamment de la taille réelle
    des ensembles (très avantageux quand les ensembles sont denses ou l'univers modeste). L'objet est immuable
    (comme frozenset) et hashable. Les deux BitSet d'une opération doivent partager le même Universe.
    """
    __slots__ = ("universe", "mask")

    def __init__(self, universe: Universe, mask: int = 0) -> None:
        if mask < 0:
            raise ValueError("le masque doit être ≥ 0")
        self.universe = universe
        self.mask = mask

    def _check(self, other: "BitSet") -> None:
        if not isinstance(other, BitSet):
            raise TypeError(f"BitSet attendu (reçu : {type(other).__name__})")
        if other.universe is not self.universe:
            raise ValueError("les deux BitSet n'ont pas le même Universe")

    def __len__(self) -> int:
        return popcount(self.mask)

    def __contains__(self, label) -> bool:
        i = self.universe.index.get(label) if isinstance(label, str) else None
        return i is not None and (self.mask >> i) & 1 == 1

    def __iter__(self):
        """Étiquettes présentes, par numéro de bit croissant (ordre alphabétique de l'univers)."""
        m = self.mask
        while m:
            low = m & -m                                  # bit à 1 de plus faible poids
            yield self.universe.labels[low.bit_length() - 1]
            m ^= low

    def __or__(self, other):
        self._check(other)
        return BitSet(self.universe, self.mask | other.mask)

    def __and__(self, other):
        self._check(other)
        return BitSet(self.universe, self.mask & other.mask)

    def __sub__(self, other):
        self._check(other)
        return BitSet(self.universe, self.mask & ~other.mask)

    def __xor__(self, other):
        self._check(other)
        return BitSet(self.universe, self.mask ^ other.mask)

    def issubset(self, other) -> bool:
        self._check(other)
        return self.mask & ~other.mask == 0

    __le__ = issubset

    def isdisjoint(self, other) -> bool:
        self._check(other)
        return self.mask & other.mask == 0

    def __eq__(self, other) -> bool:
        if isinstance(other, (set, frozenset)):
            return len(other) == len(self) and all(x in self for x in other)
        return isinstance(other, BitSet) and other.universe is self.universe and other.mask == self.mask

    def __hash__(self) -> int:
        return hash(self.mask)

    def __repr__(self) -> str:
        return "BitSet({" + ", ".join(self) + "})"


def union_of_all_but_each(masks: List[int]) -> List[int]:
    """Pour chaque i, OU de tous les masques SAUF le i-ème, en O(n) au lieu de O(n²).

    Astuce « préfixes / suffixes » : prefix[i] = OU de masks[:i], suffix[i] = OU de masks[i:] ;
    le résultat pour i est prefix[i] | suffix[i+1]. Sert à trouver les mutations UNIQUES à un échantillon."""
    n = len(masks)
    prefix = [0] * (n + 1)
    for i in range(n):
        prefix[i + 1] = prefix[i] | masks[i]
    suffix = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix[i] = suffix[i + 1] | masks[i]
    return [prefix[i] | suffix[i + 1] for i in range(n)]
