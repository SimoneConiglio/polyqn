# Vérifications du prototype

Mesures sur une machine partagée à 4 coeurs, un fil BLAS par processus, quatre processus à la fois : les temps
sont indicatifs. Ce n'est pas une comparaison de solveurs.

## Tests

152 tests passent : gradients, `J v` et `J' w` par pas complexe et différences centrées (toutes
familles, deux configurations, formes explicite et cachée) ; optimum théorique 53 713,9 de Vanderplaats sans les
bornes ; flèche comparée à la récurrence de son listing 3 ; équilibre et énergie des treillis ; Clarabel
contre SCS ; plaque uniforme contre les séries de
Timoshenko (1 %) ; caisson contre un modèle de poutre indépendant (moments et flèche).

## Petite taille, IPOPT et SLSQP (`check.py`, 24 instances)

IPOPT est ici en L-BFGS avec d'autres options (mémoire 6, `mu_strategy=adaptive`, 60 s). Les essais aux options de
n = 1 000 sont plus bas ; ce sont eux qui servent à comparer les solveurs.

Trois départs, dix pour C et Cs. Limite : 60 s. Niveaux (violation, écart) : strict (1e-6, 1e-3), large (1e-4, 1e-2).
Les références sont recalculées sur tous les essais, solveurs sans matrice compris (`summarize.py`).

| Famille | Essais | IPOPT 3.11.9, strict / large | SLSQP (scipy), strict / large |
|---|---|---|---|
| A1 | 6 | 6 / 6 | 4 / 5 |
| A2 | 6 | 6 / 6 | 5 / 6 |
| B1, B1v | 12 | 12 / 12 | 12 / 12 |
| B2 | 6 | 3 / 3 ; console : 3 hors temps | 5 / 5 ; pont : 1 arrêt LSQ, violation 26 |
| B2sym | 6 | 5 / 5 ; 1 hors temps | 6 / 6 |
| B3, B3sym | 12 | 12 / 12 | 12 / 12 |
| C | 20 | 0 / 2 | 0 / 0 |
| Cs | 20 | 9 / 19 | 10 / 17 |
| D, Dr | 12 | 12 / 12 | 12 / 12 |
| **Total** | **100** | **65 / 77** | **66 / 75** |

- A et B1 : optimum global retrouvé par les deux solveurs. SLSQP sur A rend parfois un point violé de 1e-6 à 2e-4.
- B2, B3, D, Dr : même valeur pour tous les essais qui aboutissent.
- **Corrections** : la référence de C simple a baissé trois fois : 0,651914, 0,616305 (ALGENCAN), 0,605949 (IPOPT), puis 0,592289
  (IPOPT L-BFGS aux nouvelles options). Celle de C encastrée est passée de 0,444899 à 0,443823. Les anciens verdicts sur C
  étaient donc trop favorables.
- **Cs encastrée, seuil sensible** : la référence est passée de 0,590693 à 0,590406 (HomeoQN-step), soit 0,05 % de moins. Les
  réussites strictes d'IPOPT sur Cs passent pour cela de 13 à 9. Beaucoup d'essais d'IPOPT s'arrêtent à 0,13 % : juste au-dessus du seuil.
  Elle est ensuite passée à 0,590185 (IPOPT à hessien exact, reparti d'un point de HomeoQN), voir plus bas : SLSQP passe de 11 à 10.

## Minima multiples de C et Cs (n = 100, dix départs)

Un essai est compté « KKT » si la violation est au plus 1e-6 et le résidu KKT au plus 1e-4. Écarts à la meilleure
valeur connue, sur les points violés de 1 % au plus. Second ordre non vérifié.

| Instance | Solveur | KKT | Écart : meilleur / médian / pire |
|---|---|---|---|
| C simple | IPOPT | 9 / 10 | 2,3 / 10,6 / 18,5 % |
| | IPOPT L-BFGS (options de n = 1 000) | 10 / 10 | 0 / 8,5 / 17,7 % |
| | SLSQP | 0 / 10 | 14,9 / 25,9 / 31,6 % |
| | MMA-KS | 0 / 10 | 6,9 / 10,1 / 31,5 % |
| | ALGENCAN | 3 / 10 | 4,1 / 15,1 / 32,3 % |
| | HomeoQN | 6 / 10 | 4,4 / 12,0 / 20,3 % |
| | HomeoQN-step | 4 / 10 | 2,9 / 13,5 / 27,4 % |
| C encastrée | IPOPT | 8 / 10 | 0,2 / 1,8 / 88,5 % |
| | IPOPT L-BFGS (options de n = 1 000) | 10 / 10 | 0 / 1,7 / 6,1 % |
| | SLSQP | 4 / 10 | 2,5 / 5,7 / 13,5 % |
| | MMA-KS | 0 / 10 | 5,3 / 13,1 / 19,9 % |
| | ALGENCAN | 1 / 10 | 2,3 / 7,9 / 17,6 % |
| | HomeoQN | 7 / 10 | 0,7 / 5,7 / 8,8 % |
| | HomeoQN-step | 6 / 10 | 1,7 / 6,8 / 13,7 % |
| Cs simple | IPOPT | 9 / 10 | 0,00 / 0,00 / 0,15 % |
| | IPOPT L-BFGS (options de n = 1 000) | 10 / 10 | 0,00 / 0,00 / 0,12 % |
| | SLSQP | 10 / 10 | 0,00 / 0,03 / 0,11 % |
| | ALGENCAN | 0 / 10 | 0,10 / 0,15 / 0,26 % |
| | HomeoQN (9da28d8) | 9 / 10 | 0,00 / 0,07 / 0,17 % |
| | HomeoQN-step (9da28d8) | 10 / 10 | 0,00 / 0,06 / 0,17 % |
| Cs encastrée | IPOPT | 9 / 10 | 0,17 / 0,21 / 2,5 % |
| | IPOPT L-BFGS (options de n = 1 000) | 10 / 10 | 0,17 / 0,19 / 2,5 % |
| | SLSQP | 1 / 10 | 0,09 / 0,5 / 6,5 % |
| | ALGENCAN | 0 / 10 | 0,11 / 2,6 / 6,7 % |
| | HomeoQN (9da28d8 ; b0d1205 : 6 / 10, médiane 1,2) | 6 / 10 | 0,09 / 2,1 / 6,2 % |
| | HomeoQN-step (9da28d8 ; b0d1205 : 7 / 10, médiane 0,2) | 3 / 10 | 0,09 / 1,2 / 6,2 % |

- **C est fortement multimodal** : sur la plaque simple, les 10 points KKT d'IPOPT L-BFGS ont 10 valeurs, de 0,592 à 0,697.
  Le meilleur vient d'un seul départ sur dix : la référence peut encore baisser.
- **Cs l'est beaucoup moins** : sur la plaque simple, les 19 points KKT d'IPOPT et SLSQP tiennent en 0,15 %.
  Limiter la pente suffit presque à régulariser le problème à cette taille.
- Sur C, un verdict à 1e-3 ou 1e-2 de la meilleure valeur connue mesure surtout la chance du départ.

## Solveurs sans matrice, petite taille (`check_large.py S`)

MMA-KS et ALGENCAN (SPEC, section 5). Au plus 15 blocs de 200 itérations, 240 s. Niveau à 1 % : violation 1e-2, écart 1e-2.

| Famille | Essais | MMA-KS, strict / large / 1 % | ALGENCAN, strict / large / 1 % |
|---|---|---|---|
| B2 | 6 | 0 / 0 / 0 | 2 / 4 / 6 |
| B3 | 6 | 0 / 0 / 0 | 3 / 5 / 5 |
| C | 20 | 0 / 0 / 0 | 0 / 0 / 0 |
| Cs | 20 | non applicable | 0 / 10 / 13 |
| D | 6 | 0 / 2 / 6 | 6 / 6 / 6 |

| Famille | MMA-KS : écart, violation max., temps | ALGENCAN : écart, violation max., temps |
|---|---|---|
| B2 | 2,4 à 16,3 % ; 1,0e-2 ; environ 1 s | 0 à 0,65 % ; 2,4e-4 ; 81 à 204 s |
| B3 | 7,6 à 9,9 % ; 5,4e-3 ; environ 1 s | 0 à 1,4 % ; 1,6e-5 ; 49 à 240 s |
| D | 0,10 à 0,25 % ; 2,1e-3 ; moins de 1 s | moins de 0,01 % ; 6,1e-7 ; 2 à 23 s |

- **MMA-KS** rend vite un point admissible à 1 %, mais loin de l'optimum hors de D. Un essai de B2 pont atteint la limite de
  15 blocs. 100 à 850 itérations, une factorisation chacune.
- **ALGENCAN** s'arrête le plus souvent aux 15 blocs sans satisfaire son test : 5 essais sur 6 pour B2, 14 sur 20 pour
  C, 20 sur 20 pour Cs. Il demande 40 000 à 195 000 factorisations sur B2 et B3.
- À cette taille, IPOPT fait mieux que les deux. SLSQP aussi, sauf sur C simple, où sa médiane est la moins bonne.

## Références

| Instance | Valeur | Écart à la borne |
|---|---|---|
| A1 / A2 Vanderplaats, n = 100 | 54 605,1 / 63 704,5 | 0 |
| A1 / A2 Vanderplaats, n = 10 000 | 53 749,4 / 63 665,1 | 0 |
| B1 pont, n = 135 / 9 925 | 0,466944 / 0,214530 | moins de 1e-8 |
| B2 console / pont, n = 130 | 8,64200 / 5,28344 | 0,03 % / 0,11 % |
| B3 console / pont, n = 130 | 14,0212 / 10,7506 | 62 % / 103 % |
| C simple / encastrée, n = 100 | 0,592289 / 0,443823 | pas de borne |
| Cs simple / encastrée, n = 100 | 0,988512 / 0,590185 | pas de borne |
| B2, B3, C, D, n = 1 000 | voir plus bas | |
| D console / appuyé, n = 96 | 759,41 / 444,08 kg | pas de borne |
| Dr console / appuyé, n = 96 | 761,17 / 445,76 kg | pas de borne |

Le SOCP prend 7 à 24 s à n proche de 10 000 (Clarabel, un fil).

## Coût d'une évaluation (`cost.py`, configurations de validation, taille L)

| Instance | n | m | f et c | `J v` | `J' w` | Jacobienne pleine |
|---|---|---|---|---|---|---|
| A2 | 10 000 | 5 001 | 0,1 ms | 0,8 ms | 0,8 ms | creuse |
| B1 | 9 925 | 0 | 20 ms | – | – | – |
| B2 | 9 925 | 59 568 | 20 ms | 2 ms | 2 ms | 4,7 Go |
| B3 | 9 925 | 89 343 | 20 ms | 2 ms | 2 ms | 7,1 Go |
| C | 10 000 | 10 000 | 292 ms | 14 ms | 13 ms | 0,8 Go |
| D | 9 984 | 33 284 | 0,6 ms | 0,8 ms | 0,6 ms | 2,7 Go |

## Taille moyenne et grande

- A1, A2 : IPOPT atteint l'optimum à n = 1 000 et 10 000 (moins de 4 s).
- B1, B1v : IPOPT l'atteint à n = 1 000 (moins de 10 s).
- C (n = 1 024), IPOPT : pas de point rendu en 60 s (les deux configurations), ni en 240 s (encastrée).
- B2 pont (n = 1 000, m = 6 018), SLSQP : même arrêt LSQ après 103 s, violation 27.
- B3 pont (n = 1 000, m = 9 018), SLSQP : pas de point rendu en 240 s.
- D (n = 960, m = 3 204) : aucun point rendu, par IPOPT en 60 s (console) et 100 s (appuyé), ni par SLSQP en 100 s.
- Les évaluations ne sont pas en cause (0,2 à 11 ms) : ces deux solveurs manipulent une jacobienne pleine.

## Solveurs sans matrice à n = 1 000 (`check_large.py M`, départ uniforme, 900 s)

Violation : la plus grande, sur les contraintes d'origine. « Borne » : écart à la borne inférieure SOCP.

| Instance | Solveur | f | Violation | Borne | Blocs | Itérations | Factorisations | Seconds membres | `J' w` | Temps |
|---|---|---|---|---|---|---|---|---|---|---|
| B2 console | MMA-KS | 13,7065 | 0 | 62 % | 6 | 910 | 911 | 5 462 | 1 820 | 4 s |
| | ALGENCAN | 10,1994 | 2,6e-5 | 20 % | 15 | 2 800 | 235 045 | 1 331 102 | 430 518 | 577 s |
| B2 pont | MMA-KS | 5,83989 | 0 | 20 % | 6 | 550 | 551 | 4 951 | 1 100 | 2 s |
| | ALGENCAN | 5,99482 | 1,1e-6 | 23 % | 15 | 2 800 | 181 114 | 1 496 448 | 317 977 | 607 s |
| B3 console | MMA-KS | 17,0694 | 6,3e-3 | 101 % | 3 | 600 | 601 | 4 801 | 1 800 | 2 s |
| | ALGENCAN | 16,4246 | 3,9e-4 | 94 % | 15 | 2 800 | 196 789 | 1 092 646 | 349 548 | 497 s |
| B3 pont | MMA-KS | 14,2904 | 4,8e-3 | 193 % | 4 | 800 | 801 | 9 601 | 2 400 | 3 s |
| | ALGENCAN | 12,8135 | 1,9e-8 | 162 % | 11 | 2 000 | 252 702 | 2 174 176 | 472 043 | 900 s (limite) |
| C simple | MMA-KS | 0,601115 | 2,4e-3 | – | 6 | 1 200 | 1 201 | 2 401 | 1 200 | 17 s |
| | ALGENCAN | 1,00525 | 2,4e-4 | – | 4 | 600 | 54 313 | 153 192 | 98 880 | 900 s (limite) |
| C encastrée | MMA-KS | 0,457684 | 7,7e-3 | – | 4 | 800 | 801 | 1 601 | 800 | 14 s |
| | ALGENCAN | 0,674444 | 3,1e-5 | – | 6 | 1 000 | 47 255 | 130 972 | 83 722 | 900 s (limite) |
| D console | MMA-KS | 768,453 | 9,0e-3 | – | 3 | 600 | – | – | 3 000 | 2 s |
| | ALGENCAN | 784,754 | 2,4e-5 | – | 15 | 2 800 | – | – | 622 174 | 396 s |
| D appuyé | MMA-KS | 607,045 | 8,1e-4 | – | 2 | 400 | – | – | 2 000 | 1 s |
| | ALGENCAN | 614,817 | 3,4e-9 | – | 15 | 2 724 | – | – | 478 037 | 248 s |

- **ALGENCAN ne converge sur aucune** : 5 arrêts aux 15 blocs, 3 à la limite de temps.
- **MMA-KS** satisfait son test d'arrêt (contraintes à 1 %) partout. Ce n'est pas un test d'optimalité.

## Références à n = 1 000 (`reference_runs.py`)

IPOPT avec des moyens que les solveurs comparés n'ont pas : hessien exact et, pour B2, B3 et C, déplacements pris comme
variables (forme SAND, creuse). Limite par départ : 600 s (B2, B3, C), 1 200 s (D). Un essai est convergé si, sur le problème
d'origine et toutes ses lignes, la violation est au plus 1e-6 et le résidu KKT au plus 1e-4.

| Instance | Meilleure valeur | Violation | KKT | Départ | Convergés | Valeurs KKT | Borne | Temps par départ |
|---|---|---|---|---|---|---|---|---|
| B2 console | 8,57109 | 5,2e-10 | 2e-8 | 7 départs | 7 / 7 | une seule | 8,48422 (+1,0 %) | 1 à 5 s |
| B2 pont | 5,12368 | 2,0e-11 | 3e-8 | 7 départs | 7 / 7 | une seule | 4,88220 (+4,9 %) | 2 à 5 s |
| B3 console | 14,6079 | 3,0e-10 | 2e-8 | HomeoQN-step | 7 / 7 | 14,6079 à 14,6174 | 8,48422 (+72,2 %) | 11 à 35 s |
| B3 pont | 11,4664 | 5,7e-10 | 3e-7 | infeasible | 7 / 7 | 11,4664 à 11,4783 | 4,88220 (+134,9 %) | 40 à 98 s |
| Cs simple | 0,990364 | 0 | 5e-8 | 6 départs | 14 / 14 | 0,990364 à 0,990395 | – | 24 à 58 s |
| Cs encastrée | 0,595395 (0,595392 depuis, voir « Sensibilité au départ ») | 0 | 6e-8 | HomeoQN-step | 14 / 14 | 0,595395 à 0,595515 | – | 15 à 47 s |
| D console | 763,547 | 1,0e-8 | 6e-10 | 6 départs | 6 / 7 | une seule | – | 75 à 227 s |
| D appuyé | 603,504 | 1,0e-8 | 3e-10 | 7 départs | 7 / 7 | une seule | – | 88 à 695 s |
| C simple | 0,570234 | 0 | 5e-6 | MMA-KS | 15 / 15 | 0,570234 à 0,602636 | – | 15 à 146 s |
| C encastrée | 0,369814 | 0 | 2e-5 | IPOPT-LBFGS | 15 / 15 | 0,369814 à 0,455198 | – | 4 à 95 s |

- 99 essais sur 100 convergent. **Échec** : D console, départ `infeasible`, limite de temps, violation 7,5e-3.
- Ce sont des « meilleures valeurs connues », pas des optimums globaux. Seule B2 est encadrée de près par une borne. Pour B3 la
  borne est lâche.
- Départs : ceux de l'instance (trois, dix pour C et Cs), puis les points finaux des solveurs comparés (IPOPT L-BFGS : pour C et Cs
  seulement). Les essais des versions d'avant (`results/before_*/`) n'ont plus de verdict ici mais comptent encore pour la meilleure valeur
Quatre références viennent d'un tel point final : C simple, C encastrée, Cs encastrée et Cs simple ; B3
  console aussi (14,6095 sans HomeoQN, +0,01 %).
- **Cs est bien groupé, C ne l'est pas** : 14 départs de Cs donnent des valeurs à 0,003 % (simple) et 0,02 % (encastrée) près,
  ceux de C s'étalent sur 5,7 % et 23 %. La référence de C encastrée est passée de 0,376297 à 0,369814 en repartant du point d'IPOPT
  L-BFGS : elle peut encore baisser.
- Sur C, IPOPT s'arrête souvent à sa tolérance « acceptable » ; c'est le résidu KKT recalculé qui compte.
- Dans `references.json`, D porte la valeur d'un point HomeoQN plus basse de moins de 1e-7 en relatif, grâce à sa violation
  de 2e-7 à 6e-7 : c'est le même optimum que celui d'IPOPT.

## Comparaison à n = 1 000

Un départ (uniforme), 900 s, un fil par processus, quatre processus au plus. Verdicts sur B2, B3, **Cs** et D : décision prise
de remplacer C par Cs, car sur C le verdict dépend surtout du départ. C est donné à part.

**Le solveur HomeoQN a été corrigé deux fois après avoir vu ces résultats.** Il était gelé à b0d1205.

- **7c4aff7** garde creuses, dans le QP du pas, les lignes peu remplies comme celles de pente. Correction du coût de l'algèbre linéaire,
  décidée après l'échec sur Cs, validation comprise.
- **9da28d8** (mode sans matrice seulement) change le parcours du solveur, sur tous les problèmes : l'échelle du QP vient de la longueur du
  pas précédent, au lieu d'une seconde résolution. Quand il y a plus de lignes linéaires que de variables (Cs), le nombre de contraintes
  non linéaires transmises au QP suit en plus le besoin des derniers pas. Deux constantes internes (oubli 0,7, quantile 0,9), choisies
  d'emblée et non balayées. **Mais le choix entre plusieurs variantes de la correction a été fait sur les instances de ce banc à n = 1 000,
  réglage ET validation, et sur le L-bracket.**

**La validation n'est donc plus un test indépendant pour HomeoQN**, ni pour les succès ni pour les temps. IPOPT, MMA-KS et ALGENCAN n'ont
pas été retouchés. Résultats des versions d'avant plus bas.

Les essais de HomeoQN et d'IPOPT viennent d'une même campagne (`campaign.py`, `results/campaign_9da28d8/`) : ordre des solveurs mélangé,
deux processus à la fois. Leurs temps sont comparables entre eux. **Ceux de MMA-KS et d'ALGENCAN datent d'un autre jour** : indicatifs.

| Solveur | Strict | Large | 1 % | Instances |
|---|---|---|---|---|
| HomeoQN (9da28d8) | 7 | 8 | 8 | 8 |
| HomeoQN-step (9da28d8) | 7 | 8 | 8 | 8 |
| HomeoQN et HomeoQN-step, première correction (7c4aff7) | 7 | 8 | 8 | 8 |
| HomeoQN et HomeoQN-step, code gelé (b0d1205) | 5 | 8 | 8 | 8 |
| IPOPT L-BFGS | 4 | 4 | 6 | 8 |
| MMA-KS | 0 | 0 | 2 | 6 |
| ALGENCAN | 0 | 0 | 1 | 8 |

| Instance | Solveur | Écart | Violation | KKT | Strict / large / 1 % | Évaluations | Seconds membres | `J' w` | Temps |
|---|---|---|---|---|---|---|---|---|---|
| B2 console | HomeoQN | 0,00 % | 4,3e-8 | 2e-4 | **oui** / **oui** / **oui** | 212 | 48 124 | 46 306 | 119 s |
|  | HomeoQN-step | 0,00 % | 4,7e-7 | 7e-4 | **oui** / **oui** / **oui** | 171 | 43 832 | 42 228 | 157 s |
|  | IPOPT L-BFGS | 0,02 % | 1,2e-4 | 1e-2 | non / non / **oui** | 44 | 91 356 | – | 900 s (limite) |
|  | MMA-KS | 59,9 % | 0 | 1 | non / non / non | 917 | 5 462 | 1 820 | 4 s |
|  | ALGENCAN | 19,0 % | 2,6e-5 | 4e-1 | non / non / non | 235 082 | 1 331 102 | 430 518 | 577 s |
| B2 pont | HomeoQN | 0,00 % | 7,1e-7 | 4e-3 | **oui** / **oui** / **oui** | 192 | 25 235 | 22 797 | 45 s |
|  | HomeoQN-step | 0,00 % | 4,7e-8 | 5e-4 | **oui** / **oui** / **oui** | 343 | 36 743 | 32 638 | 43 s |
|  | IPOPT L-BFGS | 0,43 % | 5,4e-4 | 4e-1 | non / non / **oui** | 19 | 66 063 | – | 900 s (limite) |
|  | MMA-KS | 14,0 % | 0 | 1 | non / non / non | 557 | 4 951 | 1 100 | 2 s |
|  | ALGENCAN | 17,0 % | 1,1e-6 | 4e-1 | non / non / non | 181 152 | 1 496 448 | 317 977 | 607 s |
| B3 console | HomeoQN | 0,00 % | 7,4e-8 | 1e-3 | **oui** / **oui** / **oui** | 119 | 45 563 | 44 545 | 148 s |
|  | HomeoQN-step | 0,00 % | 9,2e-9 | 9e-4 | **oui** / **oui** / **oui** | 163 | 52 223 | 51 033 | 181 s |
|  | IPOPT L-BFGS | 22,4 % | 0 | 1 | non / non / non | 18 | 41 704 | – | 900 s (limite) |
|  | MMA-KS | 16,9 % | 6,3e-3 | 1 | non / non / non | 604 | 4 801 | 1 800 | 2 s |
|  | ALGENCAN | 12,4 % | 3,9e-4 | 7e-1 | non / non / non | 196 824 | 1 092 646 | 349 548 | 497 s |
| B3 pont | HomeoQN | 0,11 % | 2,5e-9 | 4e-4 | non / **oui** / **oui** | 39 | 23 111 | 22 472 | 94 s |
|  | HomeoQN-step | 0,11 % | 2,1e-9 | 4e-4 | non / **oui** / **oui** | 36 | 19 344 | 18 824 | 70 s |
|  | IPOPT L-BFGS | 158,6 % | 2,9e-3 | 1 | non / non / non | 6 | 27 024 | – | 900 s (limite) |
|  | MMA-KS | 24,6 % | 4,8e-3 | 8e-1 | non / non / non | 805 | 9 601 | 2 400 | 3 s |
|  | ALGENCAN | 11,7 % | 1,9e-8 | 7e-1 | non / non / non | 252 729 | 2 174 176 | 472 043 | 900 s (limite) |
| Cs simple | HomeoQN | 0,00 % | 3,0e-7 | 2e-5 | **oui** / **oui** / **oui** | 28 | 21 792 | 21 659 | 121 s |
|  | HomeoQN-step | 0,00 % | 2,7e-7 | 2e-5 | **oui** / **oui** / **oui** | 28 | 21 789 | 21 659 | 110 s |
|  | IPOPT L-BFGS | 0,00 % | 1,1e-9 | 1e-6 | **oui** / **oui** / **oui** | 82 | 84 052 | – | 508 s |
|  | MMA-KS | non applicable | | | | | | | |
|  | ALGENCAN | 0,04 % | 2,1e-4 | 3e-2 | non / non / **oui** | 68 595 | 200 229 | 132 306 | 900 s (limite) |
| Cs encastrée | HomeoQN | 0,02 % | 3,9e-7 | 4e-5 | **oui** / **oui** / **oui** | 75 | 27 136 | 26 804 | 255 s |
|  | HomeoQN-step | 0,02 % | 1,4e-7 | 2e-5 | **oui** / **oui** / **oui** | 82 | 28 698 | 28 329 | 296 s |
|  | IPOPT L-BFGS | 0,00 % | 8,9e-9 | 2e-6 | **oui** / **oui** / **oui** | 116 | 121 974 | – | 600 s |
|  | MMA-KS | non applicable | | | | | | | |
|  | ALGENCAN | 2,86 % | 8,5e-7 | 6e-1 | non / non / non | 60 977 | 179 111 | 118 610 | 900 s (limite) |
| D console | HomeoQN | 0,00 % | 7,7e-7 | 2e-4 | **oui** / **oui** / **oui** | 52 | – | 26 245 | 43 s |
|  | HomeoQN-step | 0,00 % | 8,0e-7 | 1e-4 | **oui** / **oui** / **oui** | 54 | – | 28 508 | 37 s |
|  | IPOPT L-BFGS | 0,00 % | 1,0e-8 | 2e-8 | **oui** / **oui** / **oui** | 55 | – | – | 14 s |
|  | MMA-KS | 0,64 % | 9,0e-3 | 5e-2 | non / non / **oui** | 604 | – | 3 000 | 2 s |
|  | ALGENCAN | 2,78 % | 2,4e-5 | 5e-1 | non / non / non | 344 443 | – | 622 174 | 396 s |
| D appuyé | HomeoQN | 0,00 % | 9,1e-8 | 5e-4 | **oui** / **oui** / **oui** | 84 | – | 39 435 | 32 s |
|  | HomeoQN-step | 0,00 % | 9,2e-8 | 5e-4 | **oui** / **oui** / **oui** | 84 | – | 39 425 | 33 s |
|  | IPOPT L-BFGS | 0,00 % | 1,0e-8 | 3e-8 | **oui** / **oui** / **oui** | 84 | – | – | 52 s |
|  | MMA-KS | 0,59 % | 8,1e-4 | 6e-2 | non / non / **oui** | 403 | – | 2 000 | 1 s |
|  | ALGENCAN | 1,87 % | 3,4e-9 | 2e-1 | non / non / non | 273 410 | – | 478 037 | 248 s |

Hors verdict, plaque C (minima multiples) :

| Instance | Solveur | Écart | Violation | KKT | Strict / large / 1 % | Évaluations | Seconds membres | `J' w` | Temps |
|---|---|---|---|---|---|---|---|---|---|
| C simple | HomeoQN | 6,57 % | 8,9e-7 | 1e-3 | non / non / non | 107 | 35 384 | 34 683 | 88 s |
|  | HomeoQN-step | 8,05 % | 7,1e-9 | 1e-3 | non / non / non | 114 | 33 856 | 33 113 | 75 s |
|  | IPOPT L-BFGS | 8,04 % | 3,0e-8 | 6e-5 | non / non / non | 147 | 153 749 | – | 316 s |
|  | MMA-KS | 5,42 % | 2,4e-3 | 2 | non / non / non | 1 207 | 2 401 | 1 200 | 17 s |
|  | ALGENCAN | 76,3 % | 2,4e-4 | 8e-1 | non / non / non | 54 324 | 153 192 | 98 880 | 900 s (limite) |
| C encastrée | HomeoQN | 23,1 % | 6,0e-7 | 4e-4 | non / non / non | 89 | 26 585 | 26 099 | 43 s |
|  | HomeoQN-step | 17,6 % | 9,6e-8 | 1e-3 | non / non / non | 78 | 24 387 | 23 870 | 39 s |
|  | IPOPT L-BFGS | 1,10 % | 2,7e-8 | 3e-5 | non / non / non | 137 | 138 379 | – | 293 s |
|  | MMA-KS | 23,8 % | 7,7e-3 | 2 | non / non / non | 805 | 1 601 | 800 | 14 s |
|  | ALGENCAN | 82,4 % | 3,1e-5 | 1 | non / non / non | 47 272 | 130 972 | 83 722 | 900 s (limite) |

Une évaluation coûte une factorisation sur B, C et Cs, aucune sur D. Les seconds membres
d'IPOPT sont surtout ceux de sa jacobienne complète.

- **HomeoQN a 7 réussites strictes sur 8, IPOPT L-BFGS 4.** HomeoQN réussit B2 et B3 console, où IPOPT échoue. Tous deux réussissent Cs et D.
  Avec le code gelé : 5 contre 4.
- **Seul échec strict de HomeoQN : B3 pont**, 0,11 % pour un seuil de 0,1 %, avec les trois versions du code.
- **IPOPT au niveau 1 % : 6 au lieu de 5** dans la campagne précédente. Sur B2 pont, il a fait 19 itérations en 900 s au lieu de 15 : pour
  un essai coupé par le temps, le verdict dépend de la vitesse de la machine.
- **IPOPT garde le meilleur point sur Cs encastrée** (0,001 % contre 0,02 %) et le résidu KKT le plus petit sur Cs et D.
- **IPOPT échoue sur les treillis par coût par itération**, voir ci-dessous.
- MMA-KS est le plus rapide, mais ne réussit que D, à 1 %. ALGENCAN ne réussit que Cs simple, à 1 %.
- Un seul départ : la dispersion selon le départ n'est mesurée que sur Cs, avec cinq départs (plus bas).
- **Sensibilité** (versions d'avant) : HomeoQN refait dans une autre session, sur B2 pont, donnait le même objectif mais 179 (publiée) et
  410 (step) évaluations au lieu de 211 et 309. Chiffres transmis, pas remesurés ici.

### Temps : trois répétitions

Même campagne. Les répétitions redonnent exactement les mêmes objectifs et comptes : l'étendue ne mesure que la machine.

| Instance | HomeoQN | IPOPT L-BFGS |
|---|---|---|
| Cs encastrée | 245 à 255 s | 511 à 695 s |
| D console | 40 à 50 s | 11 à 14 s |
| D appuyé | 26 à 32 s | 52 à 66 s |

- **HomeoQN est plus rapide qu'IPOPT sur les deux Cs et sur D appuyé, IPOPT sur D console** (3 à 4 fois). Cs simple, un seul essai :
  121 s contre 508 s. Avec 7c4aff7, IPOPT était plus rapide sur Cs encastrée et sur D.
- Ce renversement vient de la correction 9da28d8, dont la variante a été choisie sur ces mêmes instances.
- HomeoQN-step n'a pas été répété : 296 s sur Cs encastrée, 37 et 33 s sur D.

### HomeoQN avant et après les corrections

Écart, évaluations et temps. Les trois versions ont tourné des jours différents, sur une machine de vitesse variable : les temps d'une
colonne à l'autre sont indicatifs. Fichiers : `results/before_7c4aff7/` (b0d1205) et `results/before_9da28d8/` (7c4aff7).

| Instance | Solveur | b0d1205 | 7c4aff7 | 9da28d8 |
|---|---|---|---|---|
| B2 console | HomeoQN | 0,000 % ; 169 ; 154 s | 0,000 % ; 169 ; 217 s | 0,000 % ; 212 ; 119 s |
|  | HomeoQN-step | 0,000 % ; 252 ; 235 s | 0,000 % ; 252 ; 348 s | 0,000 % ; 171 ; 157 s |
| B2 pont | HomeoQN | 0,000 % ; 211 ; 42 s | 0,000 % ; 211 ; 55 s | 0,000 % ; 192 ; 45 s |
|  | HomeoQN-step | 0,000 % ; 309 ; 50 s | 0,000 % ; 309 ; 65 s | 0,000 % ; 343 ; 43 s |
| B3 console | HomeoQN | 0,001 % ; 135 ; 198 s | 0,001 % ; 135 ; 278 s | 0,001 % ; 119 ; 148 s |
|  | HomeoQN-step | 0,000 % ; 232 ; 218 s | 0,000 % ; 232 ; 303 s | 0,000 % ; 163 ; 181 s |
| B3 pont | HomeoQN | 0,111 % ; 37 ; 90 s | 0,111 % ; 37 ; 122 s | 0,110 % ; 39 ; 94 s |
|  | HomeoQN-step | 0,110 % ; 40 ; 110 s | 0,110 % ; 40 ; 154 s | 0,111 % ; 36 ; 70 s |
| Cs simple | HomeoQN | 0,002 % ; 33 ; 900 s (limite) | 0,002 % ; 28 ; 274 s | 0,002 % ; 28 ; 121 s |
|  | HomeoQN-step | 0,002 % ; 29 ; 900 s (limite) | 0,002 % ; 28 ; 258 s | 0,002 % ; 28 ; 110 s |
| Cs encastrée | HomeoQN | 0,035 % ; 48 ; 900 s (limite) | 0,034 % ; 67 ; 803 s | 0,020 % ; 75 ; 255 s |
|  | HomeoQN-step | 0,038 % ; 57 ; 900 s (limite) | 0,020 % ; 71 ; 873 s | 0,020 % ; 82 ; 296 s |
| D console | HomeoQN | 0,000 % ; 55 ; 48 s | 0,000 % ; 55 ; 77 s | 0,000 % ; 52 ; 43 s |
|  | HomeoQN-step | 0,000 % ; 54 ; 44 s | 0,000 % ; 54 ; 68 s | 0,000 % ; 54 ; 37 s |
| D appuyé | HomeoQN | 0,000 % ; 90 ; 41 s | 0,000 % ; 90 ; 66 s | 0,000 % ; 84 ; 32 s |
|  | HomeoQN-step | 0,000 % ; 88 ; 39 s | 0,000 % ; 88 ; 60 s | 0,000 % ; 84 ; 33 s |

- **Aucun verdict perdu à n = 1 000** entre 7c4aff7 et 9da28d8, et des objectifs équivalents : au plus 0,014 point d'écart (Cs encastrée).
- **Cs avec b0d1205** : les quatre essais étaient coupés à 900 s, violations de 2e-6 à 6e-5.
- 7c4aff7 s'active sur tous les QP de Cs, sur aucun de B2, B3 et D (`qp_split`) ; les 12 essais de contrôle étaient identiques.
- 9da28d8 divise le nombre de QP par 1,5 à 2,7. Sur Cs encastrée, il demande plus d'évaluations (75 contre 67) et plus de seconds membres.
- C à n = 1 000 n'a été refait avec aucune des deux corrections (b0d1205).
- Transmis par une autre session, pas remesuré ici, avec 9da28d8 : Cs simple 103 s et 29 évaluations, Cs encastrée 228 s et 71 évaluations.
- **Contrôle du même jour, avec 7c4aff7** (`results/control_same_day/`) : l'ancien code relancé prenait le même temps que le nouveau sur B2 pont et D.
  IPOPT mettait alors 455 s sur Cs simple et 690 s sur Cs encastrée, 14 et 49 s sur D.

### Où passe le temps d'IPOPT L-BFGS

| Instance | Itérations | Jacobienne | Autres évaluations | Interne à IPOPT | Écart du meilleur point admissible |
|---|---|---|---|---|---|
| B2 console | 43 | 7 s | 0,1 s | 892 s | 0,68 % |
| B2 pont | 19 | 5 s | 0,0 s | 895 s | 62,15 % |
| B3 console | 18 | 5 s | 0,0 s | 895 s | 21,97 % |
| B3 pont | 6 | 2 s | 0,0 s | 897 s | 593,30 % |
| Cs simple | 79 | 37 s | 1,3 s | 469 s | 0,00 % |
| Cs encastrée | 116 | 43 s | 1,6 s | 555 s | 0,00 % |
| D console | 55 | 4 s | 0,0 s | 9 s | 0,00 % |
| D appuyé | 80 | 8 s | 0,0 s | 43 s | 0,00 % |
| C simple | 147 | 58 s | 2,1 s | 255 s | 8,04 % |
| C encastrée | 132 | 47 s | 1,8 s | 244 s | 1,10 % |

- Sur les treillis, 6 à 43 itérations en 900 s : 21 à 150 s chacune. La jacobienne n'en prend que 1 %.
- D'après les statistiques d'IPOPT sur des essais écourtés, 97 à 99 % de son temps sur B2 et B3 (90 % sur Cs) passe dans les systèmes
  linéaires de MUMPS, dont 1 % environ en substitutions : le reste est la factorisation. La jacobienne est pleine et a 3 976 à 9 018 lignes.
- L'échec vient donc du coût par itération. On ne sait pas s'il convergerait avec plus de temps ; à n = 100, avec
  les mêmes options, il réussit les 12 essais sur B2 et B3.
- Le meilleur point admissible rencontré ne change aucun verdict strict ; sur B2 console il est à 0,68 %, donc réussi au niveau large.
- **Essai écarté** : un premier essai sur B3 pont s'arrêtait en 6 s, faute de mémoire autorisée (6 Go d'adresses ; MUMPS en réserve
  10, en utilise 1,4). La limite est passée à 14 Go et l'essai a été refait.

## Réussites strictes à n = 100, avec Cs à la place de C

| Solveur | B2 (6) | B3 (6) | Cs (20) | D (6) | Total |
|---|---|---|---|---|---|
| HomeoQN (9da28d8) | 6 | 6 | 10 | 6 | 28 / 38 |
| HomeoQN-step (9da28d8) | 6 | 6 | 9 | 6 | 27 / 38 |
| HomeoQN avant (b0d1205) | 6 | 6 | 10 | 6 | 28 / 38 |
| HomeoQN-step avant (b0d1205) | 6 | 6 | 11 | 6 | 29 / 38 |
| SLSQP | 5 | 6 | 10 | 6 | 27 / 38 |
| IPOPT L-BFGS (mêmes options qu'à n = 1 000) | 6 | 6 | 9 | 6 | 27 / 38 |
| IPOPT L-BFGS (options de `check.py`, 60 s) | 3 | 6 | 9 | 6 | 24 / 38 |
| ALGENCAN | 2 | 3 | 0 | 6 | 11 / 38 |
| MMA-KS | 0 | 0 | – | 0 | 0 / 18 |

Au niveau large : HomeoQN 32 / 38 (avant : 33), HomeoQN-step 33 / 38 (avant : 34), IPOPT L-BFGS (options de n = 1 000) 37 / 38.

**Référence de Cs encastrée abaissée après coup** : 0,590406 → 0,590185 (-0,04 %, KKT 5e-7, violation nulle). Le point de départ est
l'un des 80 essais de HomeoQN décrits plus bas (graine 1020), retrouvé ici. Relancé avec ses options habituelles, IPOPT quitte ce voisinage et finit
à 0,591395 ; il faut une barrière initiale faible pour qu'il y reste. Le tableau ci-dessus tient compte de cette référence. Changements : HomeoQN
avant 29 → 28, HomeoQN-step avant 31 → 29, SLSQP 28 → 27. HomeoQN (9da28d8), IPOPT, ALGENCAN et MMA-KS ne changent pas.

**Effet de la correction 9da28d8 sur Cs encastrée.** Ailleurs les verdicts sont inchangés. Écart avant et après, pour les départs
qui avaient changé de verdict strict avec l'ancienne référence :

| Version | Départ | Avant | Après |
|---|---|---|---|
| HomeoQN | random3 | 0,110 % | 2,265 % |
| HomeoQN-step | random | 0,086 % | 0,170 % |
| HomeoQN-step | random3 | 0,110 % | 0,302 % |
| HomeoQN-step | random5 | 0,038 % | 1,981 % |
| HomeoQN-step | random6 | 0,110 % | 0,264 % |

- Avec la nouvelle référence, HomeoQN ne perd plus de verdict strict (random3 était déjà au-dessus du seuil), HomeoQN-step en perd deux.
  Mais ces cinq essais finissent tous plus haut après la correction : le compte change avec le seuil, pas la dégradation.
- Ces cas ne suffisent pas à séparer un effet de la correction de la dispersion d'un problème à minima multiples.
- **Essai plus large, fait dans une autre session, transmis et pas remesuré ici** : 80 départs appariés sur Cs encastrée (même loi que les départs
  aléatoires du banc, graines 1000 à 1079), HomeoQN publié, 7c4aff7 contre 9da28d8. Strict : 3 contre 3. Large : 16 contre 17. 20 départs
  meilleurs, 18 moins bons ; écart moyen +0,05 point (erreur type 0,09). Pas d'effet systématique détecté : les pertes de la version publiée
  s'expliquent par la dispersion. HomeoQN-step, qui perd quatre des cinq verdicts, n'a pas été testé.
- **HomeoQN tombe plus souvent qu'IPOPT dans de moins bons minima sur cette plaque.** Même source : 63 % des 80 départs finissent à environ
  5 à 7 % de la meilleure valeur. Mesuré ici sur dix départs : 4 essais de HomeoQN sur 10 au-delà de 5 %, aucun d'IPOPT L-BFGS, dont neuf
  restent sous 0,27 %.
- D'après ce qui nous a été transmis, le choix de la correction s'est fait à n = 1 000 et sur le L-bracket, pas à n = 100.

IPOPT L-BFGS aux options de n = 1 000 (`check_homeo.py ipopt S`, 240 s) : les 58 essais, C compris, s'arrêtent d'eux-mêmes, avec un
résidu KKT d'au plus 1e-4. Temps médian et étendue :

| Famille | IPOPT L-BFGS | HomeoQN |
|---|---|---|
| B2 | 48 s (27 à 232) | 1,3 s (0,9 à 2,5) |
| B3 | 21 s (7 à 36) | 1,3 s (0,5 à 2,3) |
| Cs | 0,9 s (0,5 à 47) | 3,2 s (1 à 7) ; avant : 4,6 s |
| D | 0,3 s (0,2 à 0,4) | 0,4 s (0,4 à 0,6) |

- IPOPT est lent sur les treillis, comme à n = 1 000. Sur Cs, il est plus rapide que HomeoQN à cette taille, l'inverse de n = 1 000.
- Les médianes publiées ici auparavant prenaient la plus grande des deux valeurs centrales (B3 : 32 s au lieu de 21) : corrigé.
- Le gain de 24 à 27 vient de B2 console, que les anciens essais ne finissaient pas en 60 s. Options et temps ont changé
  ensemble : l'effet de chacun n'est pas séparé.
- 5 des 10 essais d'IPOPT sur Cs encastrée finissent à 0,169 ou 0,173 % : le compte de Cs dépend beaucoup du seuil de 0,1 %.
- Temps pris un jour différent pour IPOPT et HomeoQN : indicatifs.

## Sensibilité au départ sur Cs à n = 1 000, cinq départs (`starts.py`)

Départs fixés avant les essais (SPEC, section 10). Mêmes réglages et limites que la campagne ; le départ `uniform` en est repris, les autres ont tourné ensuite,
en ordre mélangé, deux à la fois. Les totaux sur huit instances ci-dessus restent ceux du départ uniforme.

| Instance | Solveur | Strict / large / 1 % | Écart médian | Pire écart | KKT ≤ 1e-4 | Temps médian (étendue) |
|---|---|---|---|---|---|---|
| Cs simple | HomeoQN | 5 / 5 / 5 sur 5 | 0,001 % | 0,003 % | 5 / 5 | 121 s (113 à 188) |
| Cs simple | IPOPT L-BFGS | 5 / 5 / 5 sur 5 | 0,003 % | 0,004 % | 5 / 5 | 760 s (326 à 900) |
| Cs simple | HomeoQN-step (à part) | 5 / 5 / 5 sur 5 | 0,001 % | 0,003 % | 5 / 5 | 110 s (97 à 147) |
| Cs encastrée | HomeoQN | 5 / 5 / 5 sur 5 | 0,053 % | 0,055 % | 4 / 5 | 220 s (178 à 300) |
| Cs encastrée | IPOPT L-BFGS | 5 / 5 / 5 sur 5 | 0,002 % | 0,013 % | 4 / 5 | 602 s (453 à 900) |
| Cs encastrée | HomeoQN-step (à part) | 5 / 5 / 5 sur 5 | 0,053 % | 0,055 % | 4 / 5 | 197 s (156 à 296) |

- **HomeoQN et IPOPT L-BFGS réussissent les dix essais au niveau strict.** Ce que cela change à la lecture du 7 / 8 de HomeoQN : les deux réussites sur Cs ne
  tiennent pas au départ uniforme. Rien n'est appris sur B2, B3 et D, ni sur l'échec de B3 pont.
- **IPOPT est plus précis sur Cs encastrée** : écart médian 0,002 % contre 0,053 %. Le départ uniforme était le plus favorable à HomeoQN (0,021 %) ; son pire écart, 0,055 %,
  reste sous le seuil de 0,1 %, d'un facteur deux seulement : trois de ses cinq essais échoueraient à 0,05 %.
- **HomeoQN est plus rapide à chaque départ**, de 2,3 à 6,7 fois. Deux essais d'IPOPT sont coupés à 900 s, à des points déjà au niveau strict.
- **Cs encastrée est plus difficile à n = 100 qu'à n = 1 000 pour les deux solveurs** : même loi de départs, mais des minima à 5 ou 6 % n'apparaissent qu'à n = 100. Cause non établie.
- **Référence de Cs encastrée** : 0,5953949 → 0,5953925 (-0,0004 %), reprise d'un point de HomeoQN-step (`random3`), violation 0, KKT 6e-8. Aucun verdict ne change.
  Celle de Cs simple ne bouge pas. Aucun point final d'un solveur comparé n'est sous sa référence.
- Repris par IPOPT à hessien exact, les 24 nouveaux points convergent tous (KKT au plus 5e-6), à 0,003 % près sur Cs simple et 0,025 % sur Cs encastrée.
- Cinq départs, dont trois aléatoires de la même loi (30 % autour du départ uniforme) : ce n'est pas une mesure de la robustesse à des départs lointains.

| Instance | Solveur | Départ | Écart | Violation | KKT | Strict / large / 1 % | Évaluations | Temps |
|---|---|---|---|---|---|---|---|---|
| Cs simple | HomeoQN | uniform | 0,0023 % | 3e-7 | 2e-5 | oui / oui / oui | 28 | 121 s |
| Cs simple | HomeoQN | infeasible | 0,0026 % | 2e-7 | 1e-5 | oui / oui / oui | 38 | 165 s |
| Cs simple | HomeoQN | random | 0,0000 % | 6e-7 | 6e-6 | oui / oui / oui | 24 | 113 s |
| Cs simple | HomeoQN | random2 | 0,0002 % | 9e-7 | 2e-5 | oui / oui / oui | 24 | 119 s |
| Cs simple | HomeoQN | random3 | 0,0010 % | 2e-7 | 9e-6 | oui / oui / oui | 39 | 188 s |
| Cs simple | IPOPT L-BFGS | uniform | 0,0030 % | 1e-9 | 1e-6 | oui / oui / oui | 82 | 508 s |
| Cs simple | IPOPT L-BFGS | infeasible | 0,0011 % | 4e-8 | 2e-5 | oui / oui / oui | 173 | 900 s (limite) |
| Cs simple | IPOPT L-BFGS | random | 0,0030 % | 6e-9 | 2e-6 | oui / oui / oui | 94 | 760 s |
| Cs simple | IPOPT L-BFGS | random2 | 0,0035 % | 1e-8 | 3e-5 | oui / oui / oui | 61 | 326 s |
| Cs simple | IPOPT L-BFGS | random3 | 0,0013 % | 0 | 2e-5 | oui / oui / oui | 156 | 858 s |
| Cs simple | HomeoQN-step | uniform | 0,0023 % | 3e-7 | 2e-5 | oui / oui / oui | 28 | 110 s |
| Cs simple | HomeoQN-step | infeasible | 0,0026 % | 7e-7 | 3e-5 | oui / oui / oui | 38 | 128 s |
| Cs simple | HomeoQN-step | random | 0,0000 % | 1e-6 | 1e-5 | oui / oui / oui | 23 | 97 s |
| Cs simple | HomeoQN-step | random2 | 0,0002 % | 8e-7 | 2e-5 | oui / oui / oui | 24 | 106 s |
| Cs simple | HomeoQN-step | random3 | 0,0011 % | 8e-7 | 3e-5 | oui / oui / oui | 37 | 147 s |
| Cs encastrée | HomeoQN | uniform | 0,0206 % | 4e-7 | 4e-5 | oui / oui / oui | 75 | 255 s |
| Cs encastrée | HomeoQN | infeasible | 0,0548 % | 5e-7 | 2e-5 | oui / oui / oui | 41 | 178 s |
| Cs encastrée | HomeoQN | random | 0,0529 % | 3e-7 | 8e-5 | oui / oui / oui | 54 | 180 s |
| Cs encastrée | HomeoQN | random2 | 0,0447 % | 2e-7 | 7e-5 | oui / oui / oui | 93 | 300 s |
| Cs encastrée | HomeoQN | random3 | 0,0528 % | 5e-7 | 1e-4 | oui / oui / oui | 52 | 220 s |
| Cs encastrée | IPOPT L-BFGS | uniform | 0,0011 % | 9e-9 | 2e-6 | oui / oui / oui | 116 | 600 s |
| Cs encastrée | IPOPT L-BFGS | infeasible | 0,0020 % | 2e-8 | 1e-6 | oui / oui / oui | 101 | 453 s |
| Cs encastrée | IPOPT L-BFGS | random | 0,0056 % | 0 | 2e-4 | oui / oui / oui | 161 | 900 s (limite) |
| Cs encastrée | IPOPT L-BFGS | random2 | 0,0126 % | 9e-9 | 3e-6 | oui / oui / oui | 126 | 691 s |
| Cs encastrée | IPOPT L-BFGS | random3 | 0,0004 % | 8e-9 | 5e-6 | oui / oui / oui | 145 | 602 s |
| Cs encastrée | HomeoQN-step | uniform | 0,0205 % | 1e-7 | 2e-5 | oui / oui / oui | 82 | 296 s |
| Cs encastrée | HomeoQN-step | infeasible | 0,0548 % | 8e-7 | 4e-5 | oui / oui / oui | 41 | 156 s |
| Cs encastrée | HomeoQN-step | random | 0,0528 % | 4e-7 | 2e-4 | oui / oui / oui | 61 | 197 s |
| Cs encastrée | HomeoQN-step | random2 | 0,0451 % | 3e-7 | 6e-5 | oui / oui / oui | 55 | 210 s |
| Cs encastrée | HomeoQN-step | random3 | 0,0529 % | 1e-7 | 7e-5 | oui / oui / oui | 54 | 187 s |

## Nouvelle validation : instances jamais vues par HomeoQN (`holdout.py`)

La validation d'origine ayant servi au choix de la correction 9da28d8, huit instances ont été ajoutées (SPEC, section 9) : autres appuis et charges, mêmes
familles. Instances et protocole poussés avant les essais (cba44d3). Une seule campagne, aucun essai refait, solveurs inchangés.

**Réussites à n = 1 000**, départ uniforme, 900 s, strict / large / 1 % :

| Solveur | Nouvelles instances | Rappel : instances d'origine |
|---|---|---|
| HomeoQN | **8 / 8 / 8** sur 8 | 7 / 8 / 8 sur 8 |
| HomeoQN-step | **8 / 8 / 8** sur 8 | 7 / 8 / 8 sur 8 |
| IPOPT L-BFGS | 4 / 4 / 6 sur 8 | 4 / 4 / 6 sur 8 |
| MMA-KS | 0 / 2 / 2 sur 6 | 0 / 0 / 2 sur 6 |
| ALGENCAN | 0 / 2 / 2 sur 8 | 0 / 0 / 1 sur 8 |

Écart ; violation ; temps. (l) : arrêté à la limite de temps.

| Instance | Référence | HomeoQN | HomeoQN-step | IPOPT L-BFGS | MMA-KS | ALGENCAN |
|---|---|---|---|---|---|---|
| B2 mur | 3,901420 | 0,003 % ; 5e-7 ; 31 s | 0,001 % ; 4e-7 ; 36 s | 0,12 % ; 2e-4 ; 900 s (l) | 40,3 % ; 5e-3 ; 4 s | 13,0 % ; 9e-5 ; 602 s |
| B2 appuyé | 3,675770 | 0,000 % ; 2e-7 ; 64 s | 0,000 % ; 2e-9 ; 50 s | 0,62 % ; 9e-3 ; 900 s (l) | 5,9 % ; 8e-4 ; 3 s | 15,8 % ; 4e-4 ; 624 s |
| B3 mur | 10,395418 | 0,009 % ; 2e-8 ; 62 s | 0,009 % ; 6e-9 ; 71 s | 3,2 % ; 0 ; 900 s (l) | 64,6 % ; 9e-3 ; 5 s | 5,5 % ; 1e-4 ; 451 s |
| B3 appuyé | 10,417295 | 0,024 % ; 5e-8 ; 73 s | 0,024 % ; 5e-9 ; 140 s | 6,5 % ; 0 ; 900 s (l) | 23,5 % ; 5e-4 ; 2 s | 7,5 % ; 6e-7 ; 900 s (l) |
| Cs mixte | 0,712881 | 0,011 % ; 4e-7 ; 253 à 277 s | 0,011 % ; 6e-7 ; 389 s | 0,005 % ; 8e-9 ; 562 à 602 s | – | 2,2 % ; 2e-5 ; 900 s (l) |
| Cs bande | 0,889860 | 0,012 % ; 5e-7 ; 178 à 220 s | 0,011 % ; 8e-8 ; 253 s | 0,007 % ; 0 ; 532 à 699 s | – | 0,45 % ; 2e-5 ; 900 s (l) |
| D mi-travée | 381,7494 | 0,000 % ; 2e-7 ; 12 à 17 s | 0,000 % ; 2e-8 ; 12 s | 0,000 % ; 1e-8 ; 119 à 165 s | 0,40 % ; 1e-6 ; 1 s | 0,42 % ; 3e-5 ; 79 s |
| D moteur | 730,3241 | 0,000 % ; 7e-8 ; 32 à 46 s | 0,000 % ; 1e-7 ; 39 s | 0,000 % ; 1e-8 ; 11 à 14 s | 0,43 % ; 1e-6 ; 2 s | 2,4 % ; 1e-3 ; 333 s |

- **Les résultats à n = 1 000 se retrouvent sur les nouvelles instances**, verdicts et temps : HomeoQN et IPOPT réussissent Cs et D, HomeoQN seul les treillis.
  Un départ par instance.
- **Temps** : sur Cs, HomeoQN met 0,3 à 0,5 fois le temps d'IPOPT. Sur D, chacun gagne une fois : HomeoQN environ dix fois plus rapide sur « mi-travée »,
  IPOPT environ trois fois sur « moteur ». Les répétitions (trois, sur Cs et D) redonnent les mêmes objectifs.
- **Échecs d'IPOPT** : les quatre treillis, coupés à 900 s après 18 à 45 évaluations.
- **IPOPT garde un écart plus petit que HomeoQN sur les deux Cs**, comme avant.
- Résidu KKT des huit références : au plus 4e-7.
- La référence de B3 mur vient de la reprise du point de HomeoQN-step ; sans elle, 10,39772 (+0,02 %).

**Réussites à n = 100**, tous les départs (trois ; dix pour Cs), 240 s, strict / large :

| Solveur | B2 (6) | B3 (6) | Cs (20) | D (6) | Total (38) |
|---|---|---|---|---|---|
| HomeoQN | 6 / 6 | 6 / 6 | **0** / 18 | 6 / 6 | 18 / 36 |
| HomeoQN-step | 6 / 6 | 6 / 6 | **0** / 18 | 6 / 6 | 18 / 36 |
| IPOPT L-BFGS | 5 / 5 | 6 / 6 | 7 / 20 | 6 / 6 | **24 / 37** |
| SLSQP | 5 / 5 | 6 / 6 | 1 / 20 | 6 / 6 | 18 / 37 |
| ALGENCAN | 5 / 5 | 4 / 6 | 0 / 13 | 6 / 6 | 15 / 30 |
| MMA-KS | 0 / 0 | 0 / 0 | – | 0 / 0 | 0 / 0 (sur 18) |

Au niveau 1 %, ALGENCAN monte à 33 et MMA-KS à 6 (D). Les autres ne changent pas.

- **À n = 100, IPOPT fait mieux que HomeoQN, et c'est Cs qui fait la différence.** HomeoQN n'y a aucune réussite stricte sur 20. Écarts, meilleur / médian / pire :

| Instance | HomeoQN | HomeoQN-step | IPOPT L-BFGS | SLSQP |
|---|---|---|---|---|
| Cs mixte | 0,11 / 0,27 / 0,42 % | 0,12 / 0,35 / 0,48 % | 0,01 / 0,08 / 0,22 % | 0,07 / 0,37 / 0,59 % |
| Cs bande | 0,40 / 0,75 / 2,18 % | 0,40 / 0,76 / 2,18 % | 0,03 / 0,33 / 0,52 % | 0,58 / 0,78 / 0,88 % |

- **Cause** : pas un défaut de convergence. Tous ces essais de HomeoQN s'arrêtent d'eux-mêmes, admissibles, et 19 sur 20 ont un résidu KKT d'au plus 1e-4. Ils sont dans
  des minima un peu moins bons (minima ou points-selles : second ordre non vérifié). Le même constat avait été fait sur Cs encastrée.
- Repris par IPOPT à hessien exact, beaucoup de ces points descendent encore, sans toujours rejoindre la référence. Sur Cs bande, celle-ci vient d'une telle reprise
  (HomeoQN-step, `random3`) : aucun solveur comparé n'y arrive seul, et le compte strict dépend donc de l'effort mis dans la référence.
- **Autres échecs** : IPOPT sur B2 mur, départ `random`, s'arrête en 210 s en annonçant un problème localement infaisable (écart 8,8 %) ; SLSQP sur B2 appuyé, départ `uniform`,
  arrêt LSQ, violation 23 ; ALGENCAN sur B2 mur, un essai à 157 %.
- Temps médians, HomeoQN / IPOPT : B2 1,9 / 114 s, B3 0,8 / 10 s, Cs 5,6 / 1,4 s, D 0,5 / 0,3 s.

**Limites** : mêmes familles, même modèle, mêmes tailles, même auteur. Cela écarte un réglage étroit sur les appuis et charges d'origine, pas un avantage lié
au type de problème. Ces instances ont maintenant été vues : elles ne pourront plus servir de test indépendant à une version future.

## HomeoQN (`check_homeo.py`)

Mêmes instances, départs, limites de temps (240 s à n = 100, 900 s à n = 1 000) et verdicts que MMA-KS et ALGENCAN.
« HomeoQN » : code publié. « HomeoQN-step » : pas limité à 0,2 fois la plage de chaque variable (SPEC, section 6).

**n = 100** (9da28d8, sauf C : b0d1205) : les 116 essais s'arrêtent d'eux-mêmes, tous avec une violation d'au plus 1e-6.

| Famille | Essais | HomeoQN, strict / large / 1 % | HomeoQN-step, strict / large / 1 % | Évaluations | Seconds membres | `J' w` | Temps |
|---|---|---|---|---|---|---|---|
| B2 | 6 | 6 / 6 / 6 | 6 / 6 / 6 | 27 à 84 | 1 892 à 3 609 | 1 314 à 2 785 | 0,8 à 2,5 s |
| B3 | 6 | 6 / 6 / 6 | 6 / 6 / 6 | 14 à 60 | 2 109 à 4 366 | 1 874 à 3 948 | 0,5 à 2,3 s |
| C | 20 | 0 / 1 / 1 | 0 / 0 / 0 | 22 à 80 | 877 à 3 151 | 765 à 2 750 | 0,5 à 1,5 s |
| Cs | 20 | 10 / 14 / 14 | 9 / 15 / 15 | 15 à 79 | 1 200 à 4 330 | 1 074 à 4 061 | 1 à 7 s |
| D | 6 | 6 / 6 / 6 | 6 / 6 / 6 | 16 à 27 | – | 594 à 1 217 | 0,4 à 0,6 s |

**n = 1 000** : voir la comparaison plus haut.

- **Échecs** : C, dans les deux versions et aux deux tailles ; à n = 1 000 au niveau strict, B3 pont, manqué de peu (0,11 %).
  Avec b0d1205, aussi Cs, coupé par le temps dans les quatre essais. À n = 100, Cs encastrée surtout. Aucune erreur.
- **C** : les points sont admissibles, mais loin de la meilleure valeur. Repris par IPOPT, ceux de la plaque simple descendent
  encore de 4 à 7 % ; ceux de la plaque encastrée ne bougent presque pas (0,05 % au plus) : autres points KKT.
- **Optimalité moins fine** : à n = 1 000, le résidu KKT ne passe sous 1e-4 que pour Cs ; il va jusqu'à 4e-3. HomeoQN
  s'arrête sur la baisse prévue du mérite (1e-7), pas sur ce résidu.
- **La limite de pas n'apporte rien** : mêmes réussites à n = 1 000 ; 9 réussites strictes sur Cs contre 10 à n = 100. L'avantage vu avec
  b0d1205 (11 contre 10) a disparu.
- **Coût** : peu de factorisations, beaucoup de seconds membres, car la ligne de chaque contrainte active est formée. MMA-KS reste
  15 à 90 fois plus rapide à n = 1 000 sur B2, B3 et D (temps d'un autre jour), mais loin de l'optimum hors de D.
- Avertissements de matrice singulière (scipy) sur Cs : trois à n = 100, deux à n = 1 000 avec les versions d'avant, sans arrêt de l'essai. Avec 9da28d8 : un dépassement de
  capacité numérique signalé par numpy pendant la campagne, sans arrêt non plus ; l'essai concerné n'est pas identifié.
- **Même réserve que pour les autres** : un seul départ à n = 1 000. Les problèmes n'ont pas été réglés pour
  HomeoQN, mais le solveur a été corrigé sur elles, et le solveur et le banc viennent du même projet : à dire dans toute publication.

## Limites connues

- **D appuyé, n = 96** : une seule baie est entre l'encastrement et l'appui, et le modèle y annule le moment. Cette baie ne porte
  donc rien. À n = 960, il y en a quatre, et l'effet disparaît.
- **B3** : la borne ne contient pas le flambement, elle est donc lâche. Seul l'accord entre solveurs appuie la valeur.
- **sym** : même optimum que sans symétrie pour B2 et pour B3 pont ; seul B3 console change (22,24 contre 14,02).
- **Contraintes actives** de B2 et B3 vérifiées à n = 130 seulement.
- **D** : les règles de Dr ne coûtent que 0,2 à 0,4 % de masse. En validation, 52 variables sur 96 sont à leur
  borne et la résistance n'est pas active : flambement et flèche dimensionnent.
- **C** : une plaque à épaisseur libre par élément n'a sans doute pas de limite quand on raffine (nervures) ;
  c'est connu pour la compliance, non mesuré ici. Cs, avec sa pente limitée, doit y remédier : à vérifier.
- **Référence à n = 1 000** : aucune pour Dr et les variantes sym, non essayées.
- **C change avec le maillage** : la référence passe de 0,592 à 0,570 (simple) et de 0,444 à 0,370 (encastrée) entre n = 100 et 1 024.
  C'est compatible avec l'absence de limite supposée ci-dessus, sans la prouver.
- **Comptes** : ceux d'IPOPT et SLSQP hors C et Cs datent d'avant le cache de trois états éléments finis ; leurs
  factorisations ne sont pas comparables à celles des solveurs sans matrice. Les verdicts n'en dépendent pas.
- **Dix départs** : les aléatoires s'écartent d'environ 30 % du départ uniforme ; un minimum plus éloigné peut leur échapper.
