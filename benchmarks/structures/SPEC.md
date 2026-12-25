# Banc d'essai scalable pour le dimensionnement de structures — spécification (version 0, à valider)

But : comparer des optimiseurs avec gradients sur des problèmes de dimensionnement dont la taille se règle,
avec un optimum ou une borne de référence. Nom provisoire du paquet : `structures`.

## 1. Interface (`problem.py`)

    min f(x)   s.c.  c(x) <= 0 (= 0 si is_eq),  A_ub x <= b_ub,  A_eq x = b_eq,  lb <= x <= ub

| Élément | Contenu |
|---|---|
| `f(x)`, `grad(x)` | objectif et gradient |
| `c(x)`, `is_eq` | contraintes non linéaires, sans dimension |
| `jvp(x, v)`, `vjp(x, w)` | `J v` et `J' w` ; `v`, `w` : un vecteur ou une matrice de colonnes |
| `jac(x)` | la jacobienne, creuse si elle l'est ; `MemoryError` au-delà de 2 Go si elle est pleine |
| `A_ub, b_ub, A_eq, b_eq` | lignes linéaires, toujours séparées des non linéaires |
| `starts` | `uniform` (admissible), `infeasible`, `random` (graine fixe) ; pour C et Cs, sept autres aléatoires (dix en tout) |
| `meta` | famille, configuration, convexité, cas de charge, ddl, lignes linéaires, taille, répartition |
| `reference()` | A et B : optimum global ou borne inférieure (`kind`), et comment elle est obtenue |
| `counters` | factorisations, seconds membres, appels de chaque fonction |

`load("B2", "M", "validation")` donne une instance. `hidden=True` passe les lignes linéaires parmi les non
linéaires : même ensemble admissible, même optimum. L'écart entre les deux formes mesure ce que gagne un
solveur qui traite exactement les contraintes linéaires.

## 2. Familles

| Code | Problème | Lignes linéaires | Lignes non linéaires | Référence |
|---|---|---|---|---|
| A1 | Poutre console de Vanderplaats, N segments | h <= 20 b (N) | contrainte (N) | optimum global semi-analytique |
| A2 | A1 et flèche limitée, qui couple tous les segments | N | N + 1 | optimum global semi-analytique |
| B1 | Treillis, compliance minimale, volume donné | 1 | 0 | optimum global (SOCP) |
| B1v | Treillis, volume minimal, compliance donnée | 0 | 1 | optimum global (SOCP) |
| B2 | Treillis, volume ; contraintes et déplacements, 2 ou 3 cas de charge | 0 | environ 2 n L | borne (SOCP), meilleure valeur connue |
| B3 | B2 et flambement d'Euler | 0 | environ 3 n L | borne (celle de B2), meilleure valeur connue |
| B2sym, B3sym | aires égales des barres symétriques | environ n/2 égalités | comme B2, B3 | idem |
| C | Plaque sous pression, une épaisseur et un von Mises par élément | 0 | n | meilleure valeur connue |
| Cs | C et saut d'épaisseur limité entre voisins | environ 4 n | n | meilleure valeur connue |
| D | Caisson simplifié à panneaux raidis, 3 variables par panneau, 2 cas de charge | 0 | 10 par panneau + 4 | meilleure valeur connue |
| Dr | D et règles de conception linéaires | environ 4 par panneau | comme D | meilleure valeur connue |

Non réalisées : E (topologie), F (L-bracket, à rattacher depuis `../lbracket`).

Pourquoi ces références sont valables :

- **A** est un programme géométrique, convexe en variables logarithmiques. A2 se ramène à un multiplicateur
  scalaire ; la valeur duale confirme l'optimum.
- **B1, B1v** : programme conique du second ordre. La valeur est recalculée par le modèle éléments finis en un
  point admissible, et comparée à la valeur duale.
- **B2, B3** : on retire la compatibilité et le flambement. Reste un problème convexe, dont l'optimum minore
  celui du problème réel. Ce n'est pas l'optimum : l'écart à la borne n'est pas une erreur du solveur.
- **C** n'a pas de borne. « Meilleure valeur connue » veut dire la meilleure trouvée, sans garantie.
- **D** n'a pas de borne non plus.

Modèle de D (décision : partir d'un modèle simplifié ; formules dans `wingbox.py`) :

- Caisson à N baies et Np panneaux par revêtement. Variables : épaisseur de peau, hauteur et épaisseur des
  raidisseurs plats. Raidisseurs étalés, au pas fixe de 150 mm ; nervures tous les 600 mm.
- Lignes : résistance, flambement de la peau entre raidisseurs, flambement du raidisseur, flambement en colonne entre
  nervures (formules classiques, Timoshenko et Gere, *Theory of Elastic Stability*), flèche en bout.
- Couplages : centre de gravité et inertie communs aux panneaux d'une baie ; flèche limitée entre les baies ; en
  validation, un appui au quart de l'envergure rend le caisson hyperstatique et redistribue les moments.
- Règles de Dr : h <= 12 s, s <= 2 t, écart d'épaisseur de peau entre baies d'au plus 2 mm par mètre.
- Négligés : âmes et nervures, cisaillement et torsion dans les revêtements, interaction des flambements, inertie
  propre des panneaux. Moment pris au milieu de chaque baie.

Données choisies par nous, et non publiées :

- **A2** : 2,5 cm figure sur le dessin de Vanderplaats, mais son problème ne limite pas la flèche.
- **B** : charge et contrainte limite unitaires, E = 1000, aire minimale 0,02 h, flambement 1,2 h (h : maille ;
  proportionnel à h pour que le flambement ne disparaisse pas quand on raffine). Limites de déplacement réglées
  pour que contraintes et déplacements soient actifs ensemble à n = 130. Avec la première valeur essayée,
  aucune contrainte mécanique n'était active et B2 était un problème convexe déguisé.
- **C** : le rapport GERAD G-2014-71 ne donne ni le matériau, ni les bornes d'épaisseur, ni si 320 mm est le côté
  de la plaque ou du quart. Nous prenons 70 GPa, 0,3, 300 MPa, 1 à 20 mm et 320 mm pour la plaque entière.
  L'élément diffère aussi (Kirchhoff ACM contre coque d'ordre 3) : ne pas comparer les valeurs aux leurs.

- **D** : toutes les données, d'un ordre de grandeur de moyen-courrier (demi-envergure 15 m, 920 kN). Charge, appui et flèches
  limites (1 250 et 650 mm) réglés pour que flambement et flèche soient actifs ensemble à n = 96 ; une première version,
  trop peu chargée, laissait les deux tiers des variables à leur borne en validation.

## 3. Tailles et répartition

| Taille | A | B | C | D |
|---|---|---|---|---|
| S | n = 100 | 132 ou 135 | 100 | 96 |
| M | 1 000 | 992 ou 1 000 | 1 024 | 960 |
| L | 10 000 | environ 9 900 | 10 000 | 9 984 |

La répartition se fait par configuration, jamais par taille ni d'après des résultats :

| | Réglage | Validation |
|---|---|---|
| A | poutre courte (L = 300 cm, P = 80 kN) | données de Vanderplaats |
| B | console, 2 cas de charge | pont, 3 cas de charge |
| C | plaque simplement appuyée | plaque encastrée |
| D | caisson console | caisson avec appui au quart |

Une seconde validation, `holdout1` et `holdout2`, a été ajoutée ensuite : section 9.

Un solveur ne se règle que sur les configurations de réglage. HomeoQN a déjà été mis au point sur le L-bracket :
s'il est ajouté (F), il ira en réglage.

## 4. Protocole de mesure

1. **Un processus par essai** (instance, départ, solveur), avec limites de temps et de mémoire, BLAS à un fil
   (`runner.py`).
2. **Verdict recalculé** au point rendu, sans utiliser le message du solveur, toujours sur les contraintes d'origine. Trois niveaux :

   | Niveau | Violation | Écart relatif à la référence |
   |---|---|---|
   | strict | 1e-6 | 1e-3 |
   | large | 1e-4 | 1e-2 |
   | à 1 % | 1e-2 | 1e-2 |

3. **Aucun cas retiré.** Un échec reste dans les résultats avec sa cause : `time`, `memory`, `crash`, `error`,
   `infeasible`, `gap`. C'est l'inverse de Rojas-Labanda et Stolpe (2015), qui retirent pour tous les cas trop
   lourds pour un solveur.
4. **Trois coûts** : factorisations, seconds membres, temps. Une jacobienne pleine coûte min(n, m) seconds
   membres par cas de charge, un produit un seul : compter les évaluations seules cacherait cet écart.
5. **Profils de performance** par coût et par niveau. Familles convexes et non convexes séparées ; variantes à
   lignes linéaires (A, B1, sym, Cs, Dr) séparées et données sous les deux formes, explicite et cachée.
6. **Optimalité** : résidu KKT avec les meilleurs multiplicateurs positifs, commun à tous (n de quelques centaines).
   Il est donné à côté du verdict sans y entrer.
7. **Référence non certifiée** (B2, B3, C, D) : la meilleure valeur admissible de tous les solveurs et départs,
   recalculée après la comparaison et publiée avec le nom du solveur qui l'a trouvée
   (`results/references.json`). Il faut une violation d'au plus 1e-6, et qu'un des points admissibles satisfasse KKT ;
   sinon, pas de référence et pas de verdict. À n = 1 000, ces valeurs viennent d'essais séparés (`reference_runs.py`) :
   IPOPT avec hessien exact ; déplacements pris comme variables pour B2, B3, C et Cs ; lignes ajoutées par étapes pour D ;
   trois départs, dix pour C et Cs, plus les points finaux de MMA-KS, d'ALGENCAN et de HomeoQN (et d'IPOPT L-BFGS pour C et Cs). Le point est toujours jugé sur le problème
   d'origine complet. Ces essais ne sont pas des concurrents : ils utilisent plus que l'interface.
8. **Réglages** : ceux par défaut de chaque solveur, plus au besoin un jeu fixé sur les cas de réglage. Écrits
   avant de lancer la validation.
9. **Plaque** : les verdicts portent sur Cs, pas sur C (décision du responsable du banc). C sert à étudier les minima multiples.
   MMA-KS, qui ne traite pas ici les lignes linéaires, n'a pas de verdict sur Cs : « non applicable », pas un échec.
10. **Minima multiples** (C, Cs) : donner aussi, par solveur, la part d'essais arrivés à un point KKT admissible et la
   distribution des valeurs, car l'écart à la meilleure valeur mélange la qualité du solveur et la chance du départ.

## 5. Solveurs sans matrice (`matrixfree.py`)

Tous deux n'utilisent que `J' w`, jamais la jacobienne. Au plus 200 itérations par bloc et 15 blocs, sans limite globale.

**MMA-KS**, protocole de la thèse : KS borne inférieure, P = 16, move 0,5, asyinit 0,5, un agrégat par type de contrainte.
À la fin de chaque bloc, l'admissible de chaque type est corrigé par la vraie contrainte maximale, jusqu'à 1 %. Transposition :

- Admissible corrigé seulement pour les types violés ou actifs : un type inactif verrait sinon le sien croître sans fin.
- Flambement d'Euler (B3) : gardé sous forme de différence, l'admissible dépendant de x. La forme en rapport a
  divergé avec presque tous les réglages essayés en réglage.
- Pas de relaxation : x >= xmin > 0, il n'y a pas de singularité. Pas de continuation : aucun paramètre à continuer.
- Asymptotes choisies sur les configurations de réglage, puis figées : asymax 0,003 (B), 0,03 (C, D).
- Le sous-problème est celui de MMA, résolu par son dual (l'implémentation d'origine stagnait avec des asymptotes si proches).
- Variables sans borne supérieure : borne artificielle à dix fois le départ uniforme.
- Ne s'applique pas aux variantes à lignes linéaires (sym, Cs, Dr).

**ALGENCAN 3.1.1** (Andreani, Birgin, Martinez, Schuverdt) : lagrangien augmenté, solveur interne GENCAN. Multiplicateurs mis
à jour à chaque bloc. Tolérances 1e-6 (admissibilité) et 1e-5 (optimalité). Sa mise à l'échelle demande un adjoint
par ligne : elle est coupée, et remplacée par des variables et un objectif divisés par leur valeur au départ uniforme.

## 6. HomeoQN (`homeo.py`)

Deux versions, sans modifier `research/` :

- **HomeoQN** : `research/homeo_nl.py` tel que publié, avec `src/polyqn` de la branche. Commit 9da28d8 pour B2, B3, Cs et D aux deux tailles ;
  b0d1205 pour C. Le solveur était gelé à b0d1205 ; deux corrections ont été acceptées après avoir vu des résultats :
  - 7c4aff7 garde creuses les lignes peu remplies du QP. Décidée après l'échec sur Cs, validation comprise.
  - 9da28d8 (sans matrice seulement) : échelle du QP tirée du pas précédent ; sur Cs, nombre de contraintes du QP adapté au besoin des derniers
    pas. Deux constantes internes (oubli 0,7, quantile 0,9), choisies d'emblée et non balayées. **Mais le choix entre plusieurs variantes
    de la correction a été fait sur les instances de ce banc à n = 1 000, réglage ET validation, et sur le L-bracket.** Pour HomeoQN,
    la validation n'est donc plus un test indépendant.

  Résultats d'avant : `results/before_7c4aff7/` (b0d1205) et `results/before_9da28d8/` (7c4aff7 à n = 1 000, b0d1205 à n = 100).
- **HomeoQN-step** : le même, plus `homeo_max_step.patch`, appliqué à une copie temporaire au lancement. Changement de chaque
  variable limité, à chaque itération, à 0,2 fois sa plage. 0,2 vient du L-bracket et n'est pas réglé ici. Variable sans borne
  supérieure : borne de MMA-KS (dix fois le départ uniforme), pour ce calcul seulement. Un test vérifie que sans limite le
  résultat est identique au code publié, et que la limite est respectée.

Chaque essai enregistre le commit du solveur (`solver_commit`) et le nombre de QP où la correction s'active (`qp_split`) ; le lanceur
refuse un `polyqn` venu d'ailleurs que de `src/`.

Interface sans matrice (`c`, `jvp`, `vjp`, `is_eq`), problème donné sans mise à l'échelle. Réglages fixés avant les essais :
tol = 1e-7 (celui du L-bracket), ctol = 1e-6 (niveau strict), pas d'arrêt « stall », pas de limite d'évaluations. À la
limite de temps, l'itéré courant est rendu, comme pour MMA-KS et ALGENCAN.

## 7. IPOPT L-BFGS (`ipopt_lbfgs.py`)

Concurrent généraliste avec les mêmes informations que HomeoQN : forme d'origine, dérivées premières seulement.

- IPOPT 3.11.9, solveur linéaire MUMPS (celui des références). Hessien L-BFGS, mémoire 10 ; tol = 1e-7, constr_viol_tol = 1e-6 ; pas de
  limite d'itérations ; toutes les autres options par défaut. Rien n'a été réglé.
- Jacobienne complète à chaque itéré, par blocs de 256 directions, directe ou adjointe selon la moins chère ; ses seconds membres
  sont comptés. Les coefficients toujours nuls ne sont pas transmis (D n'a que des blocs) ; c'est contrôlé à chaque appel.
- IPOPT ne s'interrompt pas pendant une factorisation : il tourne dans un processus à part, arrêté net à la limite. Le verdict porte
  sur le dernier itéré ; le meilleur point admissible rencontré est donné à part.
- Limite de mémoire : 14 Go d'adresses (3 pour les autres), car MUMPS en réserve 10 et en utilise 1,4.

## 8. Commandes (depuis `benchmarks/`)

    pip install clarabel scs cyipopt        # cyipopt demande la bibliothèque IPOPT (coinor-libipopt-dev)
    export OPENBLAS_NUM_THREADS=1
    python -m pytest structures/test_structures.py
    python -m structures.check A1 A2        # solveurs tiers à petite taille ; --size M ou L : IPOPT, un départ
    sh structures/build_algencan.sh DOSSIER  # compile ALGENCAN (GPL, sources hors du dépôt)
    export ALGENCAN_LIB=DOSSIER/libalgencan.so
    python -m structures.check_large S B2   # MMA-KS et ALGENCAN ; S ou M, puis les familles : plusieurs dizaines de minutes
    python -m structures.check_homeo S B2   # HomeoQN, deux versions ; B2:tuning pour une seule configuration
    python -m structures.check_homeo ipopt M B2   # IPOPT L-BFGS
    python -m structures.campaign NOM       # n = 1 000 : HomeoQN et IPOPT, ordre mélangé, répétitions ; 75 min à deux processus
    python -m structures.campaign NOM collect   # premiers essais vers hq_*_M.json et ip_*_M.json
    python -m structures.add_kkt results/hq_B2_tuning_M.json   # résidu KKT à n = 1 000
    python -m structures.reference_runs B2 tuning 600 uniform random   # références à n = 1 000 : 600 s par départ au plus
    python -m structures.summarize          # références et verdicts de tous les essais enregistrés
    python -m structures.cost               # coût d'une évaluation
    python -m structures.holdout refs M 4   # nouvelle validation (section 9) : refs, run, polish, report

## 9. Nouvelle validation (`holdout.py`), protocole fixé avant les essais

**Pourquoi** : la variante de la correction 9da28d8 de HomeoQN a été choisie sur les instances d'origine, validation comprise. Ces
configurations-ci sont ajoutées après coup, et écrites dans le dépôt avant qu'aucun solveur comparé n'y tourne.

| Famille | `holdout1` | `holdout2` |
|---|---|---|
| B2, B3 | mur : bas encastré, charge horizontale au coin supérieur droit, verticale au milieu du haut | côté gauche encastré, coin inférieur droit appuyé, charges à 1/2 et 3/4 du haut |
| Cs | deux côtés opposés encastrés, deux simplement appuyés | deux côtés opposés encastrés, deux libres |
| D | appui rigide à mi-envergure | console, poids de 150 kN au tiers de l'envergure, multiplié par le facteur de charge |

- **Limites de déplacement** (B2, B3, D) : 0,9 fois la plus grande valeur à l'optimum sans limite, à n = 100, par IPOPT à hessien exact, arrondi à deux
  chiffres. Un premier facteur, 0,8, a été écarté : aucune contrainte mécanique n'était active sur B2 `holdout2`. À 0,9, contraintes
  (ou flambement) et déplacements sont actifs ensemble sur B2 et D. Aucun solveur comparé n'a servi à ce choix.
- **Rien d'autre ne change** : matériaux, bornes, départs, tailles, options, limites de temps (240 s et 900 s), niveaux de verdict.
- **Solveurs** : HomeoQN et HomeoQN-step à 9da28d8, IPOPT L-BFGS, MMA-KS (sauf Cs), ALGENCAN ; SLSQP à n = 100 seulement. Ordre mélangé, deux
  processus à la fois à n = 1 000 ; trois répétitions de HomeoQN et d'IPOPT sur Cs et D, pour les temps.
- **Une seule campagne.** Aucun essai n'est refait à cause de son résultat ; un échec reste avec sa cause. Seule une panne du banc ou de la machine
  autorise à refaire un essai, et elle est signalée.
- **Références** : la plus basse valeur, à violation d'au plus 1e-6, parmi les essais de `reference_runs.py` (tous les départs, puis les points finaux des
  solveurs) et les solveurs eux-mêmes. Résidu KKT calculé pour la meilleure seulement.
- **Ces configurations ne doivent servir ni à régler, ni à choisir une version d'un solveur.** Si cela arrive, elles rejoignent le réglage.
- **Limite** : ce sont les mêmes familles, le même modèle et les mêmes tailles. Le test porte sur d'autres appuis et charges, pas sur un autre type de problème.

## 10. Sensibilité au départ sur Cs à n = 1 000 (protocole fixé avant les essais)

- **Départs** : `uniform`, `infeasible`, `random`, `random2`, `random3`, fixés d'avance. Les aléatoires suivent la même loi qu'à n = 100 :
  épaisseur uniforme fois exp(U(-0,3 ; 0,3)) par élément, bornes jamais atteintes.
- **Solveurs** : HomeoQN (9da28d8) et IPOPT L-BFGS, réglages de la campagne, 900 s, deux processus, ordre mélangé. Les essais `uniform` sont ceux
  de `results/campaign_9da28d8/`, pas refaits. HomeoQN-step vient après, à part.
- **Référence** : chaque nouveau point final est repris par la méthode de référence. Si un point KKT admissible est plus bas, la référence
  change et tous les verdicts de l'instance sont recalculés, y compris ceux déjà publiés.
- Les totaux sur huit instances restent ceux du départ uniforme. Échecs et essais coupés sont gardés.
- **Cs encastrée, n = 100** : 80 départs de HomeoQN (graines 1000 à 1079, même loi) pour chercher un point plus bas, repris de la même façon.
  Ces 80 essais servent à la référence, pas au classement.
- Commandes : `python -m structures.starts run|polish|report|seeds`.
