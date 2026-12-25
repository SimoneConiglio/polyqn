HomeoQN expliqué simplement (en français)
=========================================

Cette page explique HomeoQN avec des images de mécanique, sans démonstration. Les preuves sont dans
:doc:`homeomorphism`.

L'idée en trois phrases :

1. Les contraintes **linéaires** (bornes, sauts d'épaisseur, budget) sont les parois d'une boîte. Chaque paroi
   repousse le point de calcul comme un coussin de gaz, donc le point ne peut pas sortir.
2. À l'intérieur, on avance comme avec une **matrice de raideur** : on l'estime à partir des calculs déjà faits, puis on
   résout « raideur × déplacement = effort ».
3. Les contraintes **non linéaires** (contrainte mécanique, flèche, flambement) sont remplacées, à chaque pas, par leur tangente. Le pas
   doit respecter ces tangentes.

L'exemple de la page
--------------------

Une poutre console en deux tronçons, chargée au bout. On cherche les deux hauteurs, :math:`h_1` à l'encastrement et
:math:`h_2` au bout, qui donnent la masse la plus faible. Les grandeurs sont adimensionnées.

=================  =======================================  =============
rôle               formule                                  type
=================  =======================================  =============
masse              :math:`h_1 + h_2`                        objectif
bornes             :math:`1 \le h_1, h_2 \le 3`             linéaire
saut de hauteur    :math:`h_1 - h_2 \le 0{,}5`              linéaire
flèche au bout     :math:`7/h_1^3 + 1/h_2^3 \le 1`          non linéaire
=================  =======================================  =============

Il y a donc 2 variables et 5 parois : quatre bornes et le saut de hauteur.

Étape 1 : les parois poussent
-----------------------------

Prenons d'abord une seule variable, :math:`0 \le x \le 10`. C'est un piston entre deux parois, avec un coussin de gaz de
chaque côté. À température constante, l'effort d'un coussin est inversement proportionnel à son épaisseur :

.. math:: \text{effort} = \frac{\text{poids}}{\text{distance à la paroi}}, \qquad \lambda = \frac{w}{s}.

Le « poids » :math:`w` est la quantité de gaz dans le coussin. **On règle les poids, et le piston trouve son équilibre.**

.. figure:: _static/homeo_piston.png
   :width: 80%
   :align: center

   Avec les poids 0,3 et 0,7, l'équilibre est en :math:`x = 3` : :math:`0{,}3/3 = 0{,}7/7 = 0{,}1`.

Deux conséquences :

- Tant qu'un coussin contient du gaz, le piston ne touche pas la paroi. Quel que soit le réglage, il reste dans la boîte.
- Pour toucher une paroi, il faut vider son coussin : **contrainte active = poids nul**.

Avec plusieurs variables, c'est pareil. Chaque paroi pousse perpendiculairement à elle-même, et le point se place là où la somme
des efforts est nulle. Cette position d'équilibre s'écrit :math:`x = \Phi(w)`. C'est elle que la théorie appelle la **carte**,
ou « centre analytique pondéré ».

.. math:: \underbrace{\sum_i \lambda_i\, a_i = 0}_{\text{équilibre des efforts}}, \qquad
          \underbrace{\lambda_i\, s_i = w_i}_{\text{loi du gaz}}.

Ici :math:`a_i` est la normale de la paroi :math:`i`, et :math:`s_i` la distance du point à cette paroi.

Étape 2 : déplacer le point où l'on veut
----------------------------------------

On est à l'équilibre et on veut avancer de :math:`d`. Quels poids choisir ? L'astuce est de **garder les mêmes efforts**. Des efforts
qui s'équilibrent ici s'équilibrent aussi un peu plus loin, puisque leurs directions ne changent pas. Il suffit donc
d'ajuster la quantité de gaz aux nouvelles distances :

.. math:: w_i^{\text{nouveau}} = \lambda_i \times s_i(x + d).

Le point arrive **exactement** en :math:`x + d`. Pour le piston : l'effort vaut 0,1 de chaque côté ; pour aller de 3 à 5, les distances
deviennent 5 et 5, donc les poids 0,5 et 0,5.

.. figure:: _static/homeo_map.png
   :width: 100%

   La carte sur les cinq parois de la poutre. Flèches orange : efforts des parois. Calculs faits avec le code de HomeoQN.

Et si le pas demandé traverse une paroi ? La formule donnerait un poids négatif, ce qui n'a pas de sens. On le met à
zéro, et le point **glisse le long de la paroi** (image 3) au lieu de sortir. C'est la « recherche curviligne » de la théorie.

Étape 3 : choisir le pas
------------------------

Il faut maintenant décider où aller. On connaît la pente de l'objectif, son gradient :math:`g`, mais pas sa courbure.

- **La raideur.** On compare deux calculs successifs : de combien a-t-on bougé, et de combien la pente a-t-elle changé ? C'est un
  essai de raideur, « variation d'effort sur déplacement ». En gardant les 10 derniers essais, on estime une matrice de raideur
  :math:`B`. C'est la méthode **L-BFGS**. Aucune dérivée seconde n'est calculée.
- **Le pas.** Sans contrainte, on résout :math:`B\,d = -g`, comme :math:`K u = F`.
- **Les parois.** Si le pas en traverse une, on impose qu'il s'arrête dessus et on calcule la réaction. Une paroi
  peut pousser mais pas retenir : si la réaction est négative, on la relâche. C'est la logique d'un **contact unilatéral**.
- **La flèche.** On remplace la courbe par sa tangente au point actuel, qu'on traite comme une paroi de plus. La tangente n'est pas la courbe :
  on peut donc dépasser un peu, puis corriger au pas suivant.
- **La vérification.** Un pas n'est accepté que s'il fait baisser une note, « masse + pénalité × dépassements ». Sinon on le
  raccourcit.

Chercher un pas avec une matrice :math:`B` et des contraintes tangentes est le principe d'une méthode connue, la **SQP**. HomeoQN
est donc une SQP dont les contraintes linéaires passent par la carte.

Le calcul complet sur la poutre
-------------------------------

.. figure:: _static/homeo_cantilever.png
   :width: 65%
   :align: center

   Points calculés par HomeoQN. Zone orange : flèche trop grande. Étoile : solution.

=======  ===========  ===========  =======  ==================  ====================================================
calcul   :math:`h_1`  :math:`h_2`  masse    flèche (limite 1)   ce qui se passe
=======  ===========  ===========  =======  ==================  ====================================================
1        2,400        2,800        5,200    0,552               départ, trop lourd
2        1,746        2,097        3,843    1,423               allégé, mais la flèche dépasse
3        1,958        1,737        3,695    1,123               la flèche se corrige
4        2,081        1,581        3,661    1,031               le point se pose sur la paroi « saut de hauteur »
5        2,100        1,600        3,699    1,001               il reste sur la paroi, la flèche se corrige
6        2,100        1,600        3,700    1,000               solution
=======  ===========  ===========  =======  ==================  ====================================================

La flèche est dépassée en route, **le saut de hauteur jamais** : c'est toute la différence de traitement entre les deux types de
contraintes. À la solution, les deux sont actives.

À quoi sert vraiment la carte ?
-------------------------------

La théorie parle surtout de la carte, mais **c'est la SQP qui fait l'essentiel du travail**. L'étape 3 choisit déjà des
pas qui s'arrêtent sur les parois. Il ne reste alors presque rien à plier. Nous avons compté les pas pliés par la carte :

====================================================================  ===========  ===========
version et problèmes                                                  pas essayés  pas pliés
====================================================================  ===========  ===========
linéaire (``homeo_qn.py``), 7 problèmes HS avec des inégalités         35           9
non linéaire (``homeo_nl.py``), 6 problèmes E1, 10 départs             366          0
non linéaire, structures B2, B3, Cs, D, Dr (n ≈ 100, 2 départs)       733          8
====================================================================  ===========  ===========

- Dans la version **linéaire**, la carte agit vraiment : le pas ne regarde que les parois proches, et elle rattrape les autres.
- Dans la version **non linéaire**, elle sert surtout de garde-fou : le point de calcul reste toujours dans la boîte. Quand elle ne plie pas
  le pas, le nouveau point est simplement :math:`x + d`, ou un pas raccourci dans la même direction.

Les bons résultats sur les structures ne prouvent donc pas l'intérêt de la carte. Il faudrait pour cela comparer avec le même
solveur sans elle, ce qui n'a pas été fait.

Le mot « homéomorphisme » est lui aussi un peu fort. Il voudrait dire « un jeu de poids pour chaque point, et inversement ». Or avec 5 parois et
2 variables, plusieurs jeux d'efforts s'équilibrent au même point, comme dans une structure **hyperstatique**. Un jeu de poids donne un seul
point, mais un point correspond à plusieurs jeux de poids. Cela ne crée pas de faux minimum : c'est le corollaire 5 de la théorie.

Dictionnaire pour lire la théorie
---------------------------------

===================================  ================================================================
dans la théorie                      en mécanique
===================================  ================================================================
polytope :math:`P`                   la boîte formée par les contraintes linéaires
écart :math:`s_i`                    distance du point à la paroi :math:`i`
poids :math:`\hat w_i`               quantité de gaz dans le coussin de la paroi :math:`i` (total : 1)
multiplicateur :math:`\lambda_i`     effort de la paroi, ou réaction d'appui
:math:`A^\top \lambda = 0`           équilibre des efforts
carte :math:`\Phi`                   poids → position d'équilibre
transport exact (lemme 3)            mêmes efforts, gaz ajusté aux nouvelles distances
fibre (théorème 4)                   hyperstaticité : plusieurs jeux d'efforts pour un même point
alignement (théorème 6)              toucher une paroi = vider son coussin
:math:`K = A^\top\Lambda S^{-1}A`    raideur tangente des coussins de gaz
métrique :math:`B`, L-BFGS           raideur de l'objectif, estimée par les derniers essais
ensemble actif                       parois en contact
fonction de mérite                   masse + pénalité × dépassements
QP élastique                         calcul du pas quand les tangentes se contredisent : on tolère un écart, pénalisé
===================================  ================================================================

Pour lire ensuite la théorie, les sections « The map », « Exact transport » (lemme 3) et « The method » suffisent. Les preuves peuvent être
sautées. Les figures et le calcul se refont avec ``python docs/figures/homeo_figures.py``.
