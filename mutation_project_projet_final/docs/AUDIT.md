# Audit du projet « Réseau de mutations génétiques » (Kruskal)

Audit réalisé **avant toute modification**, par lecture de `mutation_network.py`, `main_analysis.py`,
`benchmark.py`, du CSV, des sorties générées et du compte rendu PDF. Les points marqués ✔ ont été
**vérifiés en exécutant le code d'origine** (copie conservée dans `legacy_original_outputs/` pour les sorties).

Légende : **[N]** nécessaire · **[R]** recommandé · **[O]** optionnel.

## Faits sur le jeu de données (calculés, non supposés)
- 206 lignes, 12 échantillons, 106 mutations distinctes, aucune valeur manquante, aucun doublon.
- 185 lignes sur 206 ont une fraction mutante < 0,5 %, 13 ≥ 50 %. Les deux dilutions de B23 n'ont que 2 mutations.
- Distance (différence symétrique) maximale entre deux échantillons : **56**.

## 1. Bugs critiques
| # | Problème | Fichier / fonction | Pourquoi c'est grave | Solution | Niv. |
|---|---|---|---|---|---|
| 1.1 ✔ | `build_graph` ne réinitialise pas `self.graph` : reconstruire avec d'autres données garde les anciens nœuds/arêtes (13 nœuds au lieu de 1 dans notre test). | `SequenceGraph.build_graph` | Résultats faux dès qu'on fait varier le seuil sur le même objet. | Réinitialiser le graphe à chaque construction. | N |
| 1.2 ✔ | Compteurs Union-Find **faux** : `find_calls += 2` par arête, mais `UnionFind.union` de networkx appelle `find` en interne. Réel : 132 appels sur les données (affiché : 110). Le PDF explique « 110 < 2E = 132 » alors que le vrai nombre vaut 132. | `MSTBuilder.kruskal` | Chiffre présenté comme une mesure alors que c'est une estimation. | Union-Find écrit par nous qui compte chaque appel réellement exécuté. | N |
| 1.3 ✔ | `load_profiles` supprime **silencieusement** des échantillons entiers quand tous leurs mutations sont sous le seuil de fréquence (`--min-frequency 50` : 12 → 10 nœuds). | `load_profiles` | Perte de données non signalée ; changement du nombre de nœuds. | Conserver ces échantillons (profil vide) et le signaler ; option pour l'ancien comportement. | N |
| 1.4 ✔ | `main_analysis.py` fait `network.index['BN3']` en dur → `KeyError` sur tout autre jeu de données ou si BN3 est filtré. | `main` | Plantage. | Échantillon choisi par option ou premier disponible. | N |
| 1.5 | `hamming_distance` utilise `zip` : des séquences de longueurs différentes sont **tronquées sans erreur**. | `hamming_distance` | Distance fausse silencieuse. | `ValueError` si longueurs différentes. | N |
| 1.6 | `--threshold` est typé `int` : impossible d'utiliser Jaccard (valeurs dans [0,1]). `int(nx_tree.size())` tronquerait des poids flottants. | `main_analysis.py` | Bloque les distances optionnelles. | `float`, comparaison avec tolérance. | N |

## 2. Améliorations algorithmiques
- **2.1 ✔ Seuil par défaut 60 > distance max 56 → graphe complet** : le seuil ne filtre rien, alors que le texte dit « 60 = graphe connexe ». `main_analysis.py` → afficher un avertissement quand le seuil ≥ distance maximale. [N]
- **2.2** `build_graph` recalcule les O(n²·L) distances à chaque seuil. Pour l'analyse de sensibilité : calculer **une fois** la liste des paires, puis filtrer (O(n²) par seuil). [N pour la sensibilité]
- **2.3** Départage des égalités de poids : implicite (ordre du dict). Rendre explicite (poids, indice u, indice v) → résultat déterministe, identique à l'actuel. [R]
- **2.4** Arrêt anticipé quand `|MST| = n − 1` : correct, à conserver ; ajouter le nombre d'arêtes non examinées. [R]
- **2.5** Cas limites Kruskal : graphe vide / 1 nœud fonctionnent par hasard (`n−1 = −1`). Les rendre explicites et testés. [R]

## 3. Structures de données
- **3.1** Union-Find = `networkx.utils.UnionFind` (boîte noire, compteurs impossibles). Écrire le nôtre (compression de chemin + union par rang/taille, options pour comparaison). [R, forte valeur pédagogique]
- **3.2** Trie = `pygtrie` (dépendance externe) et **jamais utilisé dans l'analyse** (démonstration isolée). Écrire un Trie simple, ajouter `count_prefix`, `contains`, recherche par **position** (le label commence par la base de référence, donc « T91 » ne cherche pas la position 91…). Comparer à un scan linéaire / `bisect`. [R]
- **3.3** Graphe : `networkx.Graph` conservé (affichage, comparaison) ; ajouter `add_edge` qui refuse les boucles et gère les doublons explicitement. [R]

## 4. Scientifique / analytique
- **4.1 ✔ Biais de la différence symétrique** : d(A,B) ≥ ||A|−|B||, et un profil pauvre est « proche de tout » (les dilutions de B23, 2 mutations, deviennent des pivots de l'arbre). Offrir Jaccard et Dice **en option**, sans changer le défaut. [R]
- **4.2** Fraction mutante : 185/206 lignes < 0,5 % (probablement du bruit de séquençage, à vérifier avec les auteurs des données). Le défaut (`0.0`) mélange bruit et variants majoritaires. On ne change pas le défaut ; on ajoute un rapport clair et l'analyse de sensibilité à `--min-frequency`. [R]
- **4.3** Aucune analyse des composantes : tailles, isolés, distances intra-cluster, mutations partagées, médoïde. À ajouter, avec **avertissement** : composante connexe ≠ preuve d'ascendance ou de transmission. [R]
- **4.4** Aucune analyse de sensibilité au seuil. À ajouter (CSV + courbes). [N, demandé]
- **4.5** MST vs MSF : le code dit « FOREST » seulement en mode verbose. Systématiser (rapport, CSV). [N]

## 5. Architecture
- Les sorties sont écrites dans le dossier du code ; pas d'`--output-dir`. → `results/{csv,figures,reports}`. [R]
- `pairwise_distances.csv` recalcule toutes les distances (doublon de calcul). [R]
- Pas de validation (voir 6), pas de `logging`. [R]
- `.venv/` et `__pycache__/` dans l'archive → `.gitignore`. [R]
- Structure plate **conservée** (3 modules lisibles) ; ajout de `data_structures.py`, `analysis_tools.py`, `visualization.py` seulement.

## 6. Validation du CSV (aucune actuellement)
Fichier absent, colonnes manquantes, valeurs manquantes, mutation mal formée (`A742G` attendu), fréquence non numérique / négative / > 100, doublons, identifiant d'échantillon vide, cohérence `Mutation` ↔ `Reference_Base+Position+Mutant_Base`. Aujourd'hui : exceptions pandas brutes ou données incorrectes silencieuses. [N]

## 7. Tests
Aucun test. → suite pytest (distance, graphe, Kruskal, Union-Find, Trie, CSV), sur données synthétiques, ne dépendant pas du CSV réel. [N]

## 8. Benchmarks
- **8.1 ✔** « Kruskal vs Prim » : n'utilise **que des fonctions networkx** (pas notre code) ; titre ambigu. [N]
- **8.2** Comparaison **inéquitable** : `nx.minimum_spanning_tree` construit un nouveau graphe ; notre fonction renvoie une liste. → comparer `nx.minimum_spanning_edges` consommé en liste. [N]
- **8.3 ✔** « Meilleur de 3 » : pas de moyenne/médiane/écart-type ; bruit visible (`benchmark_density.csv` : Prim plus rapide à densité 0,7, ce que le PDF ne dit pas ; valeurs du PDF ≠ CSV). [N]
- **8.4** Un seul modèle de données ; densité imposée par le seuil, non contrôlée. Sizes fixes. [R]
- **8.5** Temps non séparés (distances / construction / tri / boucle Union-Find). [R]
- **8.6** Données synthétiques non étiquetées comme telles dans les fichiers de sortie. [N]

## 9. Visualisation
Une seule figure ; couleurs = ACM vs rejeté uniquement (pas de composantes) ; nœuds isolés non distingués ; mise en page recalculée (non cohérente) selon la connexité ; pas de figure de sensibilité/clusters ; courbes de temps sans barres d'erreur ; échelle log sans mention. [R]

## 10. Documentation
Pas de README ; compte rendu PDF avec erreurs factuelles à corriger (110 vs 132, « seuil 60 = connexe » : c'est complet, ordre Kruskal/Prim non robuste). Complexités à préciser : `build_graph` O(n²·L) avec L = taille d'un profil ; Kruskal O(E log E + E·α(n)). [R]

---

# Plan d'implémentation
| Phase | Contenu | Fichiers |
|---|---|---|
| 1. Corrections critiques | 1.1 – 1.6, réinitialisation du graphe, boucles/doublons, Union-Find propre, compteurs exacts | `mutation_network.py`, `data_structures.py` |
| 2. Fiabilité + tests | Validation CSV, distances Jaccard/Dice, Trie, pytest | `tests/*` |
| 3. Améliorations algorithmiques | Paires calculées une fois, MST/MSF explicite, vérification indépendante | `mutation_network.py`, `analysis_tools.py` |
| 4. Analyse scientifique | Rapport de graphe, clusters, sensibilité au seuil, comparaison de métriques | `analysis_tools.py`, `main_analysis.py` |
| 5. Benchmark + visualisation | Répétitions, stats, scénarios, Trie, stratégies Union-Find ; figures | `benchmark.py`, `visualization.py` |
| 6. Documentation | README, Mermaid, limites, conseils de présentation | `README.md` |
