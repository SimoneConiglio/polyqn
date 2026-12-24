# Vérifications du prototype

Mesures sur une machine partagée à 4 coeurs, un fil BLAS par processus, quatre processus à la fois : les temps
sont indicatifs. Ce n'est pas une comparaison de solveurs.

## Tests

100 tests passent en 3 s : gradients, `J v` et `J' w` par pas complexe et différences centrées (toutes
familles, deux configurations, formes explicite et cachée) ; optimum théorique 53 713,9 de Vanderplaats sans les
bornes ; flèche comparée à la récurrence de son listing 3 ; équilibre et énergie des treillis ; Clarabel
contre SCS ; plaque uniforme contre les séries de
Timoshenko (1 %) ; caisson contre un modèle de poutre indépendant (moments et flèche).

## Petite taille, IPOPT et SLSQP (`check.py`, 24 instances)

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
| C | 20 | 2 / 4 | 0 / 0 |
| Cs | 20 | 9 / 19 | 11 / 17 |
| D, Dr | 12 | 12 / 12 | 12 / 12 |
| **Total** | **100** | **67 / 79** | **67 / 75** |

- A et B1 : optimum global retrouvé par les deux solveurs. SLSQP sur A rend parfois un point violé de 1e-6 à 2e-4.
- B2, B3, D, Dr : même valeur pour tous les essais qui aboutissent.
- **Correction** : la référence de C simple était 0,651914 ; elle est maintenant 0,605949, soit 7 % de moins. ALGENCAN
  avait d'abord trouvé 0,616305, puis IPOPT 0,605949 avec les nouveaux départs. Les verdicts publiés avant sur C
  étaient donc trop favorables.
- **Cs encastrée, seuil sensible** : la référence est passée de 0,590693 à 0,590406 (HomeoQN-step), soit 0,05 % de moins. Les
  réussites strictes d'IPOPT sur Cs passent pour cela de 13 à 9.

## Minima multiples de C et Cs (n = 100, dix départs)

Un essai est compté « KKT » si la violation est au plus 1e-6 et le résidu KKT au plus 1e-4. Écarts à la meilleure
valeur connue, sur les points violés de 1 % au plus. Second ordre non vérifié.

| Instance | Solveur | KKT | Écart : meilleur / médian / pire |
|---|---|---|---|
| C simple | IPOPT | 9 / 10 | 0 / 8,1 / 15,8 % |
| | SLSQP | 0 / 10 | 12,4 / 23,0 / 28,6 % |
| | MMA-KS | 0 / 10 | 4,5 / 7,7 / 28,6 % |
| | ALGENCAN | 3 / 10 | 1,7 / 12,5 / 29,3 % |
| | HomeoQN | 6 / 10 | 2,0 / 9,5 / 17,6 % |
| | HomeoQN-step | 4 / 10 | 0,6 / 10,9 / 24,5 % |
| C encastrée | IPOPT | 8 / 10 | 0 / 1,5 / 88,0 % |
| | SLSQP | 4 / 10 | 2,2 / 5,5 / 13,2 % |
| | MMA-KS | 0 / 10 | 5,0 / 12,8 / 19,6 % |
| | ALGENCAN | 1 / 10 | 2,1 / 7,6 / 17,3 % |
| | HomeoQN | 7 / 10 | 0,4 / 5,4 / 8,6 % |
| | HomeoQN-step | 6 / 10 | 1,5 / 6,5 / 13,4 % |
| Cs simple | IPOPT | 9 / 10 | 0,00 / 0,00 / 0,15 % |
| | SLSQP | 10 / 10 | 0,00 / 0,03 / 0,11 % |
| | ALGENCAN | 0 / 10 | 0,10 / 0,15 / 0,26 % |
| | HomeoQN | 10 / 10 | 0,00 / 0,06 / 0,17 % |
| | HomeoQN-step | 10 / 10 | 0,00 / 0,06 / 0,17 % |
| Cs encastrée | IPOPT | 9 / 10 | 0,13 / 0,17 / 2,5 % |
| | SLSQP | 1 / 10 | 0,05 / 0,4 / 6,5 % |
| | ALGENCAN | 0 / 10 | 0,07 / 2,5 / 6,7 % |
| | HomeoQN | 6 / 10 | 0,05 / 1,2 / 6,2 % |
| | HomeoQN-step | 7 / 10 | 0,00 / 0,2 / 6,2 % |

- **C est fortement multimodal** : les 9 points KKT d'IPOPT sur la plaque simple ont 9 valeurs, de 0,606 à 0,702.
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
- À cette taille, IPOPT fait mieux que les deux, sauf sur B2 console, qu'il ne finit pas. SLSQP aussi, sauf sur C simple, où sa
  médiane est la moins bonne des quatre.

## Références

| Instance | Valeur | Écart à la borne |
|---|---|---|
| A1 / A2 Vanderplaats, n = 100 | 54 605,1 / 63 704,5 | 0 |
| A1 / A2 Vanderplaats, n = 10 000 | 53 749,4 / 63 665,1 | 0 |
| B1 pont, n = 135 / 9 925 | 0,466944 / 0,214530 | moins de 1e-8 |
| B2 console / pont, n = 130 | 8,64200 / 5,28344 | 0,03 % / 0,11 % |
| B3 console / pont, n = 130 | 14,0212 / 10,7506 | 62 % / 103 % |
| C simple / encastrée, n = 100 | 0,605949 / 0,444899 | pas de borne |
| Cs simple / encastrée, n = 100 | 0,988512 / 0,590406 | pas de borne |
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
| B2 console | 8,57109 | 9e-10 | 3e-8 | tous | 7 / 7 | une seule | 8,48422 (+1,0 %) | 1 à 5 s |
| B2 pont | 5,12368 | 2e-11 | 3e-8 | tous | 7 / 7 | une seule | 4,88220 (+4,9 %) | 2 à 5 s |
| B3 console | 14,6079 | 3e-10 | 2e-8 | HomeoQN | 7 / 7 | 14,6079, 14,6095 et 14,6174 | lâche (+72 %) | 11 à 35 s |
| B3 pont | 11,4664 | 6e-10 | 3e-7 | infeasible | 7 / 7 | 11,4664, 11,4712 et 11,4783 | lâche (+135 %) | 40 à 98 s |
| C simple | 0,570234 | 0 | 5e-6 | MMA-KS | 14 / 14 | 0,5702 à 0,6026 | – | 15 à 146 s |
| C encastrée | 0,376297 | 0 | 7e-6 | random3 | 14 / 14 | 0,3763 à 0,4552 | – | 4 à 95 s |
| D console | 763,547 | 1e-8 | 6e-10 | tous sauf un | 6 / 7 | une seule | – | 75 à 227 s |
| D appuyé | 603,504 | 1e-8 | 3e-10 | tous | 7 / 7 | une seule | – | 88 à 695 s |

- 69 essais sur 70 convergent. **Échec** : D console, départ `infeasible`, limite de temps, violation 7,5e-3.
- Ce sont des « meilleures valeurs connues », pas des optimums globaux. Seule B2 est encadrée de près par une borne.
- B3 a au moins trois points KKT, à 0,1 % les uns des autres.
- **C : presque chaque départ donne une valeur différente** ; dispersion de 5,7 % (simple) et 21 % (encastrée). La
  référence peut encore baisser. Sur C, IPOPT s'arrête à sa tolérance « acceptable » ; c'est le résidu KKT recalculé qui compte.
- Provenance : quatre départs par instance sont les points finaux de MMA-KS, ALGENCAN et des deux versions de HomeoQN. Deux
  références en dépendent : C simple (MMA-KS ; 0,570811 sans lui, +0,1 %) et B3 console (HomeoQN ; 14,6095 sans lui,
  +0,01 %). Les verdicts ne changeraient pas.
- Dans `references.json`, D porte la valeur d'un point HomeoQN plus basse de moins de 1e-7 en relatif, grâce à sa violation
  de 2e-7 à 6e-7 : c'est le même optimum que celui d'IPOPT.

## Verdicts de MMA-KS et ALGENCAN à n = 1 000 (essais déjà enregistrés, non relancés)

| Instance | MMA-KS : écart, violation, strict / large / 1 % | ALGENCAN : écart, violation, strict / large / 1 % |
|---|---|---|
| B2 console | 59,9 % ; 0 ; non / non / non | 19,0 % ; 2,6e-5 ; non / non / non |
| B2 pont | 14,0 % ; 0 ; non / non / non | 17,0 % ; 1,1e-6 ; non / non / non |
| B3 console | 16,8 % ; 6,3e-3 ; non / non / non | 12,4 % ; 3,9e-4 ; non / non / non |
| B3 pont | 24,6 % ; 4,8e-3 ; non / non / non | 11,7 % ; 1,9e-8 ; non / non / non |
| C simple | 5,4 % ; 2,4e-3 ; non / non / non | 76,3 % ; 2,4e-4 ; non / non / non |
| C encastrée | 21,6 % ; 7,7e-3 ; non / non / non | 79,2 % ; 3,1e-5 ; non / non / non |
| D console | 0,64 % ; 9,0e-3 ; non / non / **oui** | 2,8 % ; 2,4e-5 ; non / non / non |
| D appuyé | 0,59 % ; 8,1e-4 ; non / non / **oui** | 1,9 % ; 3,4e-9 ; non / non / non |
| **Total** | **0 / 0 / 2 sur 8** | **0 / 0 / 0 sur 8** |

- Un seul départ par instance : ces verdicts ne mesurent pas la dispersion des solveurs.
- Sur B2, l'écart de MMA-KS et d'ALGENCAN à la borne venait surtout d'eux : la borne est à 1,0 et 4,9 % de la référence.
- Les temps des références ne se comparent pas à ceux des solveurs sans matrice : elles utilisent des dérivées secondes et la
  matrice de rigidité elle-même, que l'interface du banc ne donne pas.

## HomeoQN (`check_homeo.py`)

Mêmes instances, départs, limites de temps (240 s à n = 100, 900 s à n = 1 000) et verdicts que MMA-KS et ALGENCAN.
« HomeoQN » : code publié. « HomeoQN-step » : pas limité à 0,2 fois la plage de chaque variable (SPEC, section 6).

**n = 100** : les 116 essais s'arrêtent d'eux-mêmes, tous avec une violation d'au plus 1e-6.

| Famille | Essais | HomeoQN, strict / large / 1 % | HomeoQN-step, strict / large / 1 % | Évaluations | Seconds membres | `J' w` | Temps |
|---|---|---|---|---|---|---|---|
| B2 | 6 | 6 / 6 / 6 | 6 / 6 / 6 | 27 à 85 | 1 885 à 3 677 | 1 489 à 2 821 | 0,7 à 1,7 s |
| B3 | 6 | 6 / 6 / 6 | 6 / 6 / 6 | 14 à 59 | 2 186 à 4 537 | 1 888 à 4 089 | 0,6 à 1,8 s |
| C | 20 | 0 / 2 / 2 | 0 / 1 / 1 | 22 à 80 | 877 à 3 151 | 765 à 2 750 | 0,5 à 1,5 s |
| Cs | 20 | 11 / 15 / 15 | 13 / 16 / 16 | 15 à 82 | 938 à 3 382 | 804 à 3 155 | 1 à 11 s |
| D | 6 | 6 / 6 / 6 | 6 / 6 / 6 | 16 à 27 | – | 612 à 1 197 | 0,3 à 0,6 s |

**n = 1 000**, départ uniforme. Une factorisation par évaluation sur B et C.

| Instance | Version | f | Écart | Violation | KKT | Strict / large / 1 % | Évaluations | Seconds membres | `J' w` | Temps |
|---|---|---|---|---|---|---|---|---|---|---|
| B2 console | publiée | 8,57110 | 0,00 % | 9,6e-7 | 2e-4 | oui / oui / oui | 169 | 46 959 | 45 503 | 154 s |
| | step | 8,57110 | 0,00 % | 9,1e-7 | 1e-4 | oui / oui / oui | 252 | 65 489 | 63 489 | 235 s |
| B2 pont | publiée | 5,12369 | 0,00 % | 5,7e-7 | 2e-3 | oui / oui / oui | 211 | 25 613 | 22 960 | 42 s |
| | step | 5,12369 | 0,00 % | 2,9e-7 | 5e-4 | oui / oui / oui | 309 | 35 062 | 31 152 | 50 s |
| B3 console | publiée | 14,6080 | 0,00 % | 9,7e-8 | 5e-4 | oui / oui / oui | 135 | 50 191 | 49 155 | 198 s |
| | step | 14,6079 | 0,00 % | 7,0e-8 | 2e-3 | oui / oui / oui | 232 | 74 666 | 73 144 | 218 s |
| B3 pont | publiée | 11,4791 | 0,11 % | 1,7e-9 | 4e-4 | **non** / oui / oui | 37 | 21 977 | 21 388 | 90 s |
| | step | 11,4790 | 0,11 % | 2,4e-7 | 4e-4 | **non** / oui / oui | 40 | 26 740 | 26 016 | 110 s |
| C simple | publiée | 0,607725 | 6,6 % | 8,9e-7 | 1e-3 | non / non / non | 107 | 35 384 | 34 683 | 88 s |
| | step | 0,616125 | 8,1 % | 7,1e-9 | 1e-3 | non / non / non | 114 | 33 856 | 33 113 | 75 s |
| C encastrée | publiée | 0,455197 | 21,0 % | 6,0e-7 | 4e-4 | non / non / non | 89 | 26 585 | 26 099 | 43 s |
| | step | 0,435026 | 15,6 % | 9,6e-8 | 1e-3 | non / non / non | 78 | 24 387 | 23 870 | 39 s |
| D console | publiée | 763,547 | 0,00 % | 2,6e-7 | 2e-4 | oui / oui / oui | 55 | – | 27 707 | 48 s |
| | step | 763,547 | 0,00 % | 2,0e-7 | 1e-4 | oui / oui / oui | 54 | – | 28 452 | 44 s |
| D appuyé | publiée | 603,503 | 0,00 % | 5,6e-7 | 5e-5 | oui / oui / oui | 90 | – | 42 613 | 41 s |
| | step | 603,503 | 0,00 % | 6,7e-7 | 7e-5 | oui / oui / oui | 88 | – | 42 092 | 39 s |
| **Total** | publiée | | | | | **5 / 6 / 6 sur 8** | | | | |
| | step | | | | | **5 / 6 / 6 sur 8** | | | | |

- **Échecs** : C, dans les deux versions et aux deux tailles ; B3 pont à n = 1 000 au niveau strict, manqué de peu (0,11 %).
  Aucun essai coupé par le temps, aucune erreur.
- **C** : les points sont admissibles, mais loin de la meilleure valeur. Repris par IPOPT, ceux de la plaque simple descendent
  encore de 4 à 7 % ; ceux de la plaque encastrée ne bougent presque pas (0,05 % au plus) : autres points KKT.
- **Optimalité moins fine** : à n = 1 000, le résidu KKT ne passe sous 1e-4 que pour D appuyé ; il va jusqu'à 2e-3. HomeoQN
  s'arrête sur la baisse prévue du mérite (1e-7), pas sur ce résidu.
- **La limite de pas n'apporte rien de net** : mêmes réussites à n = 1 000 ; sur B2 et B3 console elle demande 1,5 à 1,7 fois
  plus d'évaluations. Sur Cs, 13 réussites strictes contre 11, ce qui est peu avec des minima multiples.
- **Coût** : peu de factorisations, beaucoup de seconds membres, car la ligne de chaque contrainte active est formée. MMA-KS reste
  20 à 100 fois plus rapide à n = 1 000 sur B2 et B3, 3 à 5 fois sur C, 24 à 39 fois sur D, mais loin de l'optimum hors de D.
- Trois avertissements de matrice singulière (scipy) sur Cs, sans échec de l'essai.
- **Même réserve que pour les autres** : un seul départ à n = 1 000. Les problèmes n'ont pas été réglés pour
  HomeoQN, mais le solveur et le banc viennent du même projet : à dire dans toute publication.

## Limites connues

- **B3** : la borne ne contient pas le flambement, elle est donc lâche. Seul l'accord entre solveurs appuie la valeur.
- **sym** : même optimum que sans symétrie pour B2 et pour B3 pont ; seul B3 console change (22,24 contre 14,02).
- **Contraintes actives** de B2 et B3 vérifiées à n = 130 seulement.
- **D** : les règles de Dr ne coûtent que 0,2 à 0,4 % de masse. En validation, 52 variables sur 96 sont à leur
  borne et la résistance n'est pas active : flambement et flèche dimensionnent.
- **C** : une plaque à épaisseur libre par élément n'a sans doute pas de limite quand on raffine (nervures) ;
  c'est connu pour la compliance, non mesuré ici. Cs, avec sa pente limitée, doit y remédier : à vérifier.
- **Référence à n = 1 000** : aucune pour Cs, Dr et les variantes sym, non essayées.
- **C change avec le maillage** : la référence passe de 0,606 à 0,570 (simple) et de 0,445 à 0,376 (encastrée) entre n = 100 et 1 024.
  C'est compatible avec l'absence de limite supposée ci-dessus, sans la prouver.
- **Comptes** : ceux d'IPOPT et SLSQP hors C et Cs datent d'avant le cache de trois états éléments finis ; leurs
  factorisations ne sont pas comparables à celles des solveurs sans matrice. Les verdicts n'en dépendent pas.
- **Dix départs** : les aléatoires s'écartent d'environ 30 % du départ uniforme ; un minimum plus éloigné peut leur échapper.
