# QEWO appliquée au contrôle d'un pendule inversé à n segments

Implémentation de **QEWO** (Quantum-Enhanced Weight Optimization, Jura & Udrescu,
[arXiv:2504.14568](https://arxiv.org/abs/2504.14568)) : un réseau de neurones apprend à garder en
équilibre, vers le haut, un pendule à n segments. Les poids sont optimisés **sans gradient** : pour
chaque poids, on évalue N valeurs candidates, puis un circuit de Grover sélectionne la meilleure.

## Fichiers

| Fichier | Rôle |
|---|---|
| `qewo_pendule.py` | **Tout le code Python** : pendule, réseau, QEWO, évaluation, visualisation, auto-tests |
| `Main.qs` | Circuit de Grover en Q# (étape 5 de QEWO), exécuté sur le simulateur du QDK |
| `requirements.txt` | `numpy`, `pygame`, `qdk` |

## Utilisation

```bash
pip install -r requirements.txt
python qewo_pendule.py tester                          # 16 auto-tests, sans QDK
python qewo_pendule.py entrainer                       # circuit Q# (QDK), 10 epochs
python qewo_pendule.py entrainer --circuit emulation   # même circuit émulé en NumPy
python qewo_pendule.py entrainer --segments 4 --epochs 20 --csv suivi.csv
python qewo_pendule.py entrainer --reprendre           # reprend le modèle sauvegardé
python qewo_pendule.py entrainer --alpha-min 0.1     # borne basse de alpha (l'article ne donne pas de valeur)
python qewo_pendule.py entrainer --cout plafonne      # autre forme de la perte L (l'article n'en impose pas)
python qewo_pendule.py evaluer                         # réseau vs PD vs sans commande
python qewo_pendule.py visualiser                      # animation (Espace, R, P, Échap)
```

Un epoch dure environ 7 min avec les paramètres par défaut (mesuré sur une machine de test) : environ
1 h 10 pour 10 epochs. Le temps est dominé par l'évaluation classique des candidats (étape 3).

## Le pendule

Tiges uniformes, angles absolus depuis la verticale descendante (θ = π : position haute). Équations de
Lagrange avec matrice de masse, termes de Coriolis et gravité ; moteurs aux articulations (couple
`Q_i = τ_i − τ_(i+1)`), frottement visqueux articulaire, intégration Runge-Kutta 4. Les auto-tests
vérifient le modèle contre la solution analytique du pendule simple, l'énergie cinétique calculée
depuis la géométrie, les symboles de Christoffel, et la conservation de l'énergie (convergence en h⁴).
Un correcteur PD stabilise le pendule avec le couple maximal choisi : l'objectif est atteignable.

## Correspondance avec QEWO (étapes de l'article)

1. Poids uniformes dans [−1, 1], réseau sans biais, activation tanh.
2. Par couche, strictement l'une après l'autre, et par poids : σ de la couche, intervalle
   [w − ασ, w + ασ], N candidats `x_k = w − ασ + k·2ασ/(N−1)`.
3. Perte de chaque candidat par une passe avant classique.
4. M = { k : L_k ≤ min(L) + tol_ratio · min(L) }.
5. Grover sur M pour trouver k* tel que L(x_k*) = min(L), par la recherche de minimum décrite dans
   l'article (l'oracle marque les valeurs plus basses que le minimum provisoire ; on mesure ; on recommence).
6. w ← x_k*, min(L) ← L(x_k*).
7. α ← max(γ_down·α, α_min) si la perte baisse, min(γ_up·α, α_max) sinon.

Paramètres de l'expérience 1 de l'article : 1 couche cachée de 32 neurones, N = 32 (cachée) et 64
(sortie), α = 0,1, γ_down = 0,95, γ_up = 1,05, tol_ratio = 0,05 (cachée) et 0,1 (sortie), 10 epochs,
80 % / 20 % entraînement / test.

## Ce que l'article ne précise pas (choix faits ici)

- **Tâche** : sortie tanh (couples) au lieu de softmax ; perte = coût d'un épisode du pendule.
- **min(L) initial** : l'article dit « une valeur donnée (par ex. 5) ». Elle sert de minimum provisoire
  initial de l'étape 5 ; elle doit dépasser toute perte atteignable (`min_l_init = 1e9`).
- **α_min = 0,01, α_max = 1,0** : mentionnés sans valeur.
- **Mini-batch** : un epoch = une passe sur tous les poids avec un mini-batch de 8 épisodes ; min(L) est
  ré-évalué à chaque epoch (les pertes de lots différents ne sont pas comparables).
- **Mises à jour séquentielles** (le papier dit « simultanément » sans préciser).
- **Dropout** (cité dans l'expérimentation, pas dans les étapes) : absent ; **L2** : implémenté,
  `lambda_l2 = 0`.
- **Mesure invalide** : le circuit est relancé (20 essais au plus).

## Résultats observés (circuit émulé, un seul cœur, paramètres de l'article sauf mention)

| Pendule | Essai | Résultat |
|---|---|---|
| 1 segment | 10 epochs | perte de test 0,64 → 0,0037 (PD 0,0032) ; sur 100 épisodes jamais vus : 100 % de réussite, perte 0,0056 (PD 0,0049) |
| 2 segments | `alpha_min` = 0,01, 4 epochs | perte de test ≈ 29, stagne ; α tombe à 0,01 dès l'epoch 2 |
| 2 segments | `alpha_min` = 0,1, 10 epochs | perte de test 31 → 21, mais 0 % de réussite et 0,08 s debout en moyenne (sans commande : 0,37 s) |
| 2 segments | coût `plafonne`, 5 epochs | perte de test 1,16 → 1,13 ; 0,08 s debout |
| 3 segments | `alpha_min` = 0,01, 4 epochs | perte de test 29,5 → 28,2 ; 0 % de réussite |

**Lecture.** QEWO apprend à stabiliser un pendule à 1 segment. À 2 et 3 segments, avec ces réglages et
ces durées, le réseau n'apprend pas à rester debout : la perte baisse, mais le réseau apprend surtout à
tomber autrement. L'indicateur « debout (s) » de `evaluer` le montre ; ne jugez pas seulement sur la perte.
Les causes ne sont pas démontrées. Non testé : plus de 10 epochs à 2 et 3 segments, un mini-batch plus
grand, `alpha_min` = 0,1 à 3 segments.

## Limites

- Les N pertes sont évaluées classiquement **avant** le circuit (étape 3 de l'article) : aucun gain de
  temps sur l'entraînement complet. Le circuit n'a que ⌈log₂ N⌉ + 1 qubits (6 pour N = 32, 7 pour N = 64).
- Tout est simulé ; aucun matériel quantique n'est utilisé.
- Le résultat de l'entraînement n'est pas garanti : la méthode est suivie à la lettre, quel que soit le résultat.
