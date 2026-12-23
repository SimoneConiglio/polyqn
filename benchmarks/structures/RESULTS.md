# Vérifications du prototype

Mesures sur une machine partagée à 4 coeurs, un fil BLAS par processus, quatre processus à la fois : les temps
sont indicatifs. Ce n'est pas une comparaison de solveurs.

## Tests

78 tests passent en moins de 2 s : gradients, `J v` et `J' w` par pas complexe et différences centrées (toutes
familles, deux configurations, formes explicite et cachée) ; optimum théorique 53 713,9 de Vanderplaats sans les
bornes ; flèche comparée à la récurrence de son listing 3 ; équilibre et énergie des treillis ; Clarabel
contre SCS ; plaque uniforme contre les séries de
Timoshenko (1 %) ; caisson contre un modèle de poutre indépendant (moments et flèche).

## Petite taille, solveurs tiers (`check.py`, 24 instances x 3 départs)

Niveau strict : violation 1e-6, écart 1e-3. Limite : 60 s.

| Famille (6 essais par solveur) | IPOPT 3.11.9 | SLSQP (scipy) |
|---|---|---|
| A1 | 6 | 4 ; 2 infaisables |
| A2 | 6 | 5 ; 1 infaisable |
| B1 | 6 | 6 |
| B1v | 6 | 6 |
| B2 | 3 ; 3 hors temps | 5 ; 1 infaisable |
| B2sym | 5 ; 1 hors temps | 6 |
| B3 | 6 | 6 |
| B3sym | 6 | 6 |
| C | 2 ; 4 écarts | 0 ; 5 infaisables, 1 écart |
| Cs | 5 ; 1 écart | 4 ; 1 infaisable, 1 écart |
| D | 6 | 6 |
| Dr | 6 | 6 |
| **Total** | **63 / 72** | **60 / 72** |

Au niveau large (1e-4, 1e-2) : 66 et 63.

- A et B1 : optimum global retrouvé par les deux solveurs.
- B2, B3 : les deux solveurs trouvent la même valeur, sauf B2 console où IPOPT ne finit jamais en 60 s.
- C : plusieurs minima locaux, 5 % d'écart au plus entre points IPOPT quasi stationnaires. La référence est la
  valeur d'IPOPT lui-même : ses succès sur C ne prouvent donc rien.
- D, Dr : même valeur pour les deux solveurs et les trois départs, en environ 1 s au plus.
- SLSQP, B2 pont, départ uniforme : arrêt de son sous-problème LSQ (« More than 3*n iterations »), violation 30.
- SLSQP sur A : violations de 1e-6 à 2e-4 au point rendu.

## Références

| Instance | Valeur | Écart à la borne |
|---|---|---|
| A1 / A2 Vanderplaats, n = 100 | 54 605,1 / 63 704,5 | 0 |
| A1 / A2 Vanderplaats, n = 10 000 | 53 749,4 / 63 665,1 | 0 |
| B1 pont, n = 135 / 9 925 | 0,466944 / 0,214530 | moins de 1e-8 |
| B2 console / pont, n = 130 | 8,64200 / 5,28344 | 0,03 % / 0,11 % |
| B3 console / pont, n = 130 | 14,0212 / 10,7506 | 62 % / 103 % |
| C simple / encastrée, n = 100 | 0,651914 / 0,447025 | pas de borne |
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
- **B2, B3, C et D n'ont donc encore été résolus par aucun solveur tiers à n = 1 000.** Les évaluations ne sont pas en
  cause (0,2 à 11 ms) : ces deux solveurs manipulent une jacobienne pleine. Il faudra au moins un solveur tiers sans matrice.

## Limites connues

- **B3** : la borne ne contient pas le flambement, elle est donc lâche. Seul l'accord entre solveurs appuie la valeur.
- **sym** : même optimum que sans symétrie pour B2 et pour B3 pont ; seul B3 console change (22,24 contre 14,02).
- **Contraintes actives** de B2 et B3 vérifiées à n = 130 seulement.
- **D** : les règles de Dr ne coûtent que 0,2 à 0,4 % de masse. En validation, 52 variables sur 96 sont à leur
  borne et la résistance n'est pas active : flambement et flèche dimensionnent.
- **C** : une plaque à épaisseur libre par élément n'a sans doute pas de limite quand on raffine (nervures) ;
  c'est connu pour la compliance, non mesuré ici. Cs, avec sa pente limitée, doit y remédier : à vérifier.
