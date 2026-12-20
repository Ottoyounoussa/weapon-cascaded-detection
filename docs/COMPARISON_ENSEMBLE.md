# Comparaison ensemble vs v2

## Configuration

3 modèles ResNet18 identiques à v2 (dataset `datasets/rehead/metadata_balanced.csv`
inchangé, `class_weights` fixes [5.0, 1.0], régularisation/augmentation
identiques), ne différant que par le seed (0/42/123, contrôlant
initialisation des poids de la tête + ordre de mélange des batches).
`scripts/train_rehead_ensemble.py` (entraînement des 3 modèles),
`scripts/evaluate_ensemble.py` (vote majoritaire + moyenne pondérée).

## Val set identique (1005 true_gun + 201 FP)

| Configuration | Recall FP | Precision FP | Macro F1 | Δ recall vs v2 |
|---|---|---|---|---|
| v2 (référence) | 0.552 | 0.541 | 0.7275 | - |
| Modèle A seul (seed 0) | 0.522 | 0.568 | 0.7286 | -5.4% |
| Modèle B seul (seed 42) | **0.612** | 0.461 | 0.7057 | **+10.9%** |
| Modèle C seul (seed 123) | 0.517 | 0.528 | 0.7141 | -6.3% |
| Vote majoritaire | 0.537 | 0.568 | **0.7329** | -2.7% |
| Moyenne pondérée | 0.527 | 0.570 | 0.7307 | -4.5% |

## Analyse

**Variance entre modèles individuels : réelle et non négligeable.** Recall
FP varie de 0.517 (seed 123) à 0.612 (seed 42) selon le seed seul, à
configuration strictement identique par ailleurs — un écart-type de 0.043
et une étendue de 0.095 (9.5 points) sur seulement 3 tirages. Cela confirme
que la performance de v2 (0.552) se situe elle-même dans cette même bande
de variance liée au seed, plutôt que d'être une valeur "stable" — un
constat important pour l'interprétation de tous les résultats précédents
(v2 à v5) : une partie des écarts de quelques points de pourcentage observés
d'une version à l'autre peut simplement refléter cette variance
d'entraînement, pas un effet réel de la modification testée.

**Gain apporté par l'ensemble : mitigé, dépend de la métrique priorisée.**
Les deux stratégies d'agrégation (vote majoritaire, moyenne pondérée)
améliorent legèrement le macro F1 par rapport à v2 (+0.7% et +0.4%) et la
precision FP (+5.1% et +5.3%), mais **dégradent le recall FP** (-2.7% et
-4.5%) — la métrique jusqu'ici traitée comme prioritaire dans ce projet.
Ceci s'explique mécaniquement : le modèle B (seed 42), qui est le seul à
dépasser v2 sur le recall (+10.9%), se fait "voter contre" par A et C
(tous deux plus conservateurs) dans le vote majoritaire, et tiré vers le
bas dans la moyenne — l'ensemble converge vers le comportement médian/
consensuel des 3 modèles, pas vers celui du modèle le plus agressif sur les
FP.

**Meilleure stratégie de vote** : le vote majoritaire obtient le meilleur
macro F1 de toute l'expérience (0.7329, y compris au-delà de v2), et une
precision FP légèrement supérieure à la moyenne pondérée. Si le critère de
sélection était le macro F1, le vote majoritaire serait la meilleure
configuration testée à ce jour. Mais sur le recall FP, aucune des deux
stratégies d'ensemble ne dépasse v2, et le modèle B seul (sans ensemble)
reste la meilleure option isolée sur cette métrique spécifique — au prix
d'une precision nettement dégradée (0.461, la plus faible de toute
l'expérience).

## Verdict

### Ensemble équivalent à v2 → garder v2 (plus simple)

Ni le vote majoritaire ni la moyenne pondérée ne dépassent v2 sur la
métrique prioritaire (recall FP) — les deux sont légèrement inférieurs
(-2.7% et -4.5%), dans un écart comparable à la variance de seed observée
entre modèles individuels (jusqu'à 10.9 points). Le gain sur macro F1 et
precision est réel mais marginal (<1% pour le macro F1). Compte tenu du
coût opérationnel de maintenir et faire tourner 3 modèles pour un ensemble
plutôt qu'un seul, sans gain net sur le recall FP, **v2 reste la version
retenue** pour le pipeline de re-vérification.

## Prochaine étape

Ne pas déployer l'ensemble en l'état. Deux pistes potentielles, hors
périmètre de cette étape :
1. La variance observée (0.517-0.612 selon le seed) suggère qu'un
   ré-entraînement de v2 avec un seed différent pourrait, par chance,
   atteindre un recall FP proche de celui du modèle B (0.612) — mais ce
   serait un résultat non reproductible/non maîtrisé plutôt qu'une
   amélioration méthodique.
2. Un ensemble pondéré vers le modèle le plus agressif sur le recall
   (plutôt qu'un vote à parts égales) pourrait capter le bénéfice du
   modèle B sans le diluer — non testé ici, à explorer si cette piste
   était reprise.

Le pipeline complet (Étape 4/5) continue de s'appuyer sur **v2**, seule
version modifiée par aucune des expériences v3/v4/v5/ensemble.
