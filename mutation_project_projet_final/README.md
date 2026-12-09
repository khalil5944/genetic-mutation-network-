# Réseau de mutations génétiques — Kruskal, Union-Find, Trie

Projet de **Structures de données avancées en Python** (ING-INFO 1). Les échantillons génétiques sont
représentés par l'ensemble de leurs mutations ; on construit un graphe de similarité et on calcule son
**arbre couvrant minimal** (ACM) ou sa **forêt couvrante minimale** (FCM) avec l'algorithme de Kruskal.

## 1. Contexte scientifique
`data/reported_mutations.csv` contient, pour 12 échantillons (B23, ses dilutions, BN1 en deux réplicats,
BN3 à BN9), les mutations rapportées (ex. `A742G` : base A en position 742 remplacée par G) et leur
fraction mutante (%). Le projet **ne reconstruit pas les séquences** : il compare des listes de mutations.

⚠️ Interprétation : un cluster (composante connexe) signifie « relié par une chaîne d'échantillons proches ».
Ce n'est **pas** une preuve d'ascendance commune ni de transmission. Les mutations rapportées dépendent de
la profondeur de séquençage et du seuil de fréquence (dans ce fichier, la plupart des lignes ont une fraction
< 0,5 %) ; l'option `--min-frequency` permet d'en étudier l'effet.

## 2. Objectifs
Graphe pondéré · Kruskal avec Union-Find · choix et justification des structures · complexités ·
validation expérimentale et comparaison à `networkx` · analyses de clusters et de sensibilité au seuil.

## 3. Algorithmes et structures de données
| Élément | Implémentation | Complexité |
|---|---|---|
| Distance (défaut) | différence symétrique `|A Δ B|` (option : Jaccard, Dice) | O(\|A\|+\|B\|) |
| Toutes les distances | `compute_pairwise_distances` (une seule fois) | O(n²·L) |
| Graphe | `networkx.Graph` (dict de dicts) enveloppé par `SequenceGraph` | O(n+E) espace |
| Union-Find | **classe maison** `UnionFind` : compression de chemins + union par rang/taille | O(α(n)) amorti |
| Kruskal | `kruskal_forest` : tri + Union-Find, arrêt anticipé à n−1 arêtes | O(E log E) |
| Trie | **classe maison** `Trie` / `MutationTrie` (par étiquette et par position) | insertion O(m), `count_prefix` O(p), liste O(p+S) |
| Table de hachage | `dict` Python (index échantillon → profil) | O(1) moyen |
| **Ensemble : `HashSet`** | **classe maison** : table de hachage à chaînage séparé, redimensionnement à charge 0,75 | add/contains O(1) amorti ; ∪ O(\|A\|+\|B\|) ; ∩ O(min) |
| **Ensemble : `BitSet`** | **classe maison** : un entier-masque par profil (1 bit par mutation possible) | ∪ ∩ − Δ en O(u/64) ; cardinal = popcount |
| Mutations uniques par échantillon | union de « tous sauf un » par préfixes/suffixes de masques | O(n) unions au lieu de O(n²) |
| Médoïde d'un cluster | échantillon de somme de distances minimale | O(k²) par cluster |

*(n échantillons, E arêtes, L taille d'un profil, m longueur d'une clé, p longueur d'un préfixe, S taille de la sortie, k taille d'un cluster.)*
Le tri domine Kruskal ; en pratique la construction des distances O(n²·L) domine l'ensemble.

### Manipulation des ensembles
Un profil est un ensemble de mutations ; toute la distance repose sur des opérations d'ensembles.
Trois implémentations interchangeables (`--set-impl set|hashset|bitset`, défaut `set`) donnent **exactement
les mêmes distances, graphes et ACM** (testé) :

| | Principe | Quand c'est utile |
|---|---|---|
| `set` Python | table de hachage en C | défaut, simple |
| `HashSet` | table de hachage écrite en Python (pédagogique : seaux, collisions, redimensionnement) | comprendre le fonctionnement interne ; plus lent (Python pur) |
| `BitSet` | bit i = mutation i présente ; `A Δ B` = `a ^ b`, `|A|` = popcount | distances de toutes les paires : rapide quand l'univers (nb de mutations possibles) est modeste |

```python
from data_structures import Universe
u = Universe.from_profiles(profiles)          # numérote les mutations (ordre alphabétique)
a, b = u.encode(profiles["BN3"]), u.encode(profiles["BN4"])
len(a ^ b), len(a & b), list(a - b)           # distance, mutations communes, mutations propres à BN3
```
Les ensembles servent aussi à **donner un sens aux arêtes** : `csv/mst_edge_details.csv` donne pour chaque arête de
l'ACM les mutations communes (A ∩ B) et propres à chaque extrémité (A − B, B − A) ; `csv/sample_set_summary.csv`
donne, par échantillon, les mutations présentes chez lui seul ; le rapport donne le noyau (∩ de tous) et le
pan-ensemble (∪ de tous).

```mermaid
flowchart LR
  CSV[reported_mutations.csv] --> V[load_dataset<br/>validation + rapport]
  V --> P[profils: échantillon → set de mutations]
  P --> D[distances de toutes les paires]
  D --> G[SequenceGraph<br/>arête si d ≤ seuil]
  G --> K[kruskal_forest + UnionFind]
  K --> R[ACM ou FCM]
  G --> C[clusters = composantes]
  D --> S[sensibilité au seuil]
  P --> T[MutationTrie]
  R & C & S --> O[CSV + figures + rapport]
```

```mermaid
flowchart TD
  A[trier les arêtes par poids, puis rang] --> B{reste-t-il une arête<br/>et |ACM| < n−1 ?}
  B -- non --> Z[fin : ACM si 1 composante, sinon FCM]
  B -- oui --> C[uf.union u,v]
  C -- fusion réussie --> D[accepter l'arête]
  C -- déjà même ensemble --> E[rejeter : cycle]
  D --> B
  E --> B
```

## 4. Architecture
```
mutation_network.py   chargement/validation CSV, distances, MutationTrie, SequenceGraph, kruskal_forest, MSTBuilder
data_structures.py    UnionFind (compteurs exacts), Trie, HashSet, Universe/BitSet, sans dépendance externe
analysis_tools.py     rapport de graphe, vérification, clusters, sensibilité, comparaison des distances
visualization.py      figures (disposition commune, composantes colorées, légendes)
main_analysis.py      analyse complète des données réelles (CLI)
benchmark.py          benchmarks sur données SYNTHÉTIQUES (CLI)
tests/                141 tests pytest (données synthétiques)
data/                 jeu de données d'origine, inchangé
results/              csv/, figures/, reports/ (+ results/threshold_20/ : exemple avec seuil 20)
docs/                 AUDIT.md (audit et plan), compte rendu d'origine
legacy_original_outputs/  sorties de la version d'origine, conservées pour comparaison
```
L'API d'origine est conservée (`load_profiles`, `profile_distance`, `hamming_distance`, `SequenceGraph`,
`MutationTrie`, `MSTBuilder`). Sur les données réelles, l'ACM obtenu est **identique** à celui de la version d'origine
(11 arêtes, poids 182).

## 5. Installation
Python ≥ 3.9 :
```bash
pip install -r requirements.txt     # pandas, networkx, matplotlib, scipy, pytest
```
`pygtrie` n'est plus nécessaire (Trie maison). `scipy` sert à la disposition Kamada-Kawai.

## 6. Utilisation
```bash
python main_analysis.py                                   # analyse par défaut (seuil 60, distance d'origine)
python main_analysis.py --threshold 20 --min-frequency 1.0
python main_analysis.py --metric jaccard --compare-metrics
python main_analysis.py --thresholds 5,10,20,30,40 --quiet --output-dir results/run1
python benchmark.py --quick                               # démo rapide
python benchmark.py --repeats 10 --sizes 50,100,200,400
python -m pytest                                          # tests
```
Options de `main_analysis.py` : `--input`, `--metric {symmetric_difference,jaccard,dice}`, `--threshold`,
`--min-frequency`, `--set-impl`, `--prefix`, `--position`, `--sample`, `--thresholds`, `--compare-metrics`, `--output-dir`,
`--dpi`, `--seed`, `--strict`, `--drop-empty-samples`, `--quiet`.
Options de `benchmark.py` : `--repeats`, `--seed`, `--sizes`, `--scenarios`, `--quick`, `--output-dir`.

## 7. Sorties
| Fichier | Contenu |
|---|---|
| `csv/pairwise_distances.csv`, `csv/mst_edges.csv` | comme avant |
| `csv/graph_summary.csv` | nœuds, arêtes, densité, degré moyen, composantes, isolés, ACM/FCM, compteurs Union-Find |
| `csv/cluster_summary.csv` | par cluster : membres, mutations par échantillon, mutations partagées, distances moyenne/max, médoïde |
| `csv/threshold_sensitivity.csv` | pour chaque seuil : arêtes, composantes, isolés, densité, degré moyen, arêtes et poids de l'ACM/FCM |
| `csv/metric_comparison.csv` | ACM de chaque distance comparé à la distance d'origine |
| `csv/mutation_sharing.csv` | nombre d'échantillons par mutation (via le Trie) |
| `csv/mst_edge_details.csv`, `csv/sample_set_summary.csv` | opérations d'ensembles : communs / propres par arête, mutations uniques par échantillon |
| `figures/graph_original.png`, `mst_network.png`, `clusters_network.png` | réseau, ACM/FCM (couleur = poids), clusters ; même disposition, étiquettes sans chevauchement |
| `figures/mst_tree.png` | l'ACM/FCM dessiné **comme un arbre** (racine = centre, un niveau par profondeur) |
| `figures/distance_heatmap.png` | matrice de toutes les distances, échantillons ordonnés le long de l'arbre |
| `figures/mutation_matrix.png` | matrice échantillons × mutations (représentation directe des ensembles) |
| `figures/threshold_vs_components.png`, `threshold_vs_density.png`, `threshold_sensitivity.png` | sensibilité au seuil |
| `reports/analysis_report.md` | rapport généré à partir des valeurs calculées |
| `csv/synthetic_*.csv`, `figures/benchmark_charts.png`, `figures/benchmark_sets.png`, `reports/benchmark_report.md` | benchmarks **synthétiques** (dont `synthetic_set_implementations.csv`) |

## 8. Méthodologie des benchmarks
Données **synthétiques** uniquement (sauf une ligne « real » de référence) ; trois modèles (groupes autour de 5
ancêtres, séquences uniformes, profils très similaires) ; densité contrôlée par le seuil, taux de mutation
variable. Chaque mesure : 1 échauffement + `--repeats` mesures, moyenne / médiane / écart-type / minimum.
Étapes mesurées séparément (distances, construction, Kruskal). Comparaison équitable : notre Kruskal contre
`networkx.minimum_spanning_edges` converti en liste (`minimum_spanning_tree` mesuré à part). Poids total
comparé à networkx à chaque fois. Les compteurs Union-Find sont des comptages exacts.
**Les chiffres ne sont pas copiés dans ce README : voir `results/reports/benchmark_report.md`** (générés par
l'exécution). Lecture : un écart de quelques % est du bruit si l'écart-type est du même ordre.

## 9. Ce qui a changé par rapport à la version d'origine
Voir `docs/AUDIT.md`. Corrections principales : graphe réinitialisé à chaque construction ; compteurs
Union-Find exacts (l'ancien « 110 find » ignorait les `find` internes de `union` : 132 réels avec networkx) ;
validation du CSV ; plus de suppression silencieuse d'échantillons (`--min-frequency` : l'échantillon vide est
conservé et signalé ; `--drop-empty-samples` redonne l'ancien comportement) ; `hamming_distance` refuse les
longueurs différentes ; avertissement quand le seuil ≥ distance maximale (le graphe à seuil 60 est **complet**,
pas seulement « connexe »).

## 10. Limites
- Distance sur listes de mutations rapportées, pas sur séquences complètes ; le fichier ne dit pas ce qui est
  « absent » (non rapporté vs non muté).
- La différence symétrique est ≥ ||A|−|B||, donc un profil pauvre (les dilutions de B23) est proche de tous les
  autres et devient un pivot de l'ACM ; Jaccard/Dice réduisent ce biais (voir `metric_comparison.csv`).
  Dice n'est pas une métrique (inégalité triangulaire).
- Avec des poids égaux, plusieurs ACM sont valides ; notre départage est déterministe mais arbitraire.
- Seulement 12 échantillons réels : aucune conclusion statistique ; les clusters ne prouvent pas une transmission.
- La disposition 2D des figures est une projection approximative des distances.
- Notre Kruskal est en Python pur avec compteurs : il peut être plus lent que celui de networkx (voir benchmark).
- `HashSet` (Python pur) est nettement plus lent que le `set` natif (écrit en C) : il sert à comprendre, pas à accélérer. `BitSet` n'est avantageux que si l'univers de mutations est modeste et fixé à l'avance (un entier de u bits par profil).
- Dans le benchmark Trie, `bisect` sur liste triée est plus rapide que notre Trie pour lister les résultats ;
  l'avantage du Trie est `count_prefix` et l'insertion incrémentale.

## 11. Améliorations possibles
Prim avec tas (maison) ; Union-Find sur indices entiers (tableaux) ; distance pondérée par la fréquence mutante ;
bootstrap / seuils de fréquence ; lecture de FASTA ; comparaison avec un clustering hiérarchique (single linkage
= même arbre que l'ACM).