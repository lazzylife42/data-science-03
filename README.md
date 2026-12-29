# data-science-03 : The Present

Comprendre les données des chevaliers (30 features) avant de prédire `knight` (Jedi / Sith).

Prérequis : [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`, sans droits admin).

```sh
uv sync
uv run ex00/Histogram.py
uv run ex01/Correlation.py
uv run ex02/points.py
uv run ex03/standardization.py
uv run ex04/Normalization.py
uv run ex05/split.py Train_knight.csv
```

Sans écran (Codespaces, backend `Agg`), les graphes sont sauvés en `.svg` au lieu d'être affichés.

`utils/utils.py` contient le code commun (`ROOT`, `load_or_exit`, `correlation_factor`, `show_or_save`). Il est installé comme paquet par `uv sync`, d'où `from utils.utils import ...` sans `sys.path`.

## Base

- **Feature** : colonne d'entrée. **Target** : ce qu'on veut prédire, ici `knight`.
- `Train_knight.csv` contient `knight`, `Test_knight.csv` non.
- **Moyenne** : somme / nombre.
- **Variance** : moyenne des écarts au carré. Population : diviser par `n`. Échantillon : par `n - 1` (correction de Bessel). `pandas` utilise `n - 1` par défaut.
- **Écart-type** : racine carrée de la variance, dans l'unité d'origine.

## ex00 : Histogrammes

**TLDR** : un histogramme par feature, pour voir la forme de chaque distribution.

- Figure 1 : les distributions de `Test_knight.csv`.
- Figure 2 : les distributions de `Train_knight.csv`, colorées par `knight` (`hue`). Deux couleurs bien séparées = feature utile pour distinguer les camps.
- **Figure** = la fenêtre entière, **Axes** = un sous-graphe. `axes.flatten()` transforme la grille 2D en liste.
- `seaborn` est construit sur `matplotlib` : `sns` dessine le contenu statistique, `plt` gère la structure.

## ex01 : Corrélation

**TLDR** : classer les features par force de lien avec `knight`.

$$r = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2 \cdot \sum (y_i - \bar{y})^2}}$$

- -1 à 1 : proche de 0 = pas de relation **linéaire**.
- Le `1/n` de la covariance s'annule avec celui du dénominateur.
- `knight` est encodé `Jedi=1`, `Sith=0`. Inverser l'encodage inverse le **signe**, pas la force.

| les plus liées | r | les moins liées | r |
|---|---|---|---|
| Empowered | 0.794 | Midi-chlorien | 0.008 |
| Prescience | 0.790 | Push | -0.019 |
| Stims | 0.787 | Deflection | -0.026 |

## ex02 : Nuages de points

**TLDR** : deux features bien corrélées à `knight` séparent les camps, deux features peu corrélées les mélangent.

| paire | effet |
|---|---|
| `Empowered` / `Prescience` | deux nuages distincts |
| `Deflection` / `Survival` | nuages superposés |

4 graphes : les deux paires, sur Train (couleur par `knight`) et sur Test (une seule couleur, camp inconnu).

## ex03 : Standardisation (z-score)

**TLDR** : chaque colonne passe à moyenne 0 et écart-type 1. La forme du nuage ne change pas, seulement les axes.

$$z = \frac{x - \bar{x}}{\sigma}$$

- Les valeurs ne sont pas bornées.
- Utile pour les modèles sensibles à l'échelle (KNN, SVM, régression logistique, PCA).
- `select_dtypes(include="number")` écarte `knight` (texte), rajoutée ensuite pour la couleur.

## ex04 : Normalisation (min-max)

**TLDR** : chaque colonne est ramenée entre 0 et 1.

$$x_{norm} = \frac{x - min}{max - min}$$

- Borne stricte, mais sensible aux **outliers** : une seule valeur extrême écrase les autres.

En ex03 et ex04, chaque fichier est mis à l'échelle avec **ses propres** statistiques (suffisant pour visualiser). Pour entraîner un modèle, on apprend les statistiques sur le train et on les réutilise sur le test.

## ex05 : Split

**TLDR** : `Train_knight.csv` est découpé en 80 % `Training_knight.csv` (318 lignes) et 20 % `Validation_knight.csv` (80 lignes).

| fichier | rôle |
|---|---|
| Training | le modèle apprend |
| Validation | on règle et on mesure (réponse connue) |
| Test | prédiction finale (réponse inconnue) |

- **Pourquoi 80/20** : compromis entre assez de données pour apprendre et assez pour que le score soit fiable.
- `stratify` : même proportion Jedi / Sith dans les deux fichiers (vérifié par le graphe).
- `random_state=42` : découpage reproductible.

## Notes Python

- `lambda x: x * 2` : fonction anonyme, une seule expression.
- `sorted(d.items(), key=lambda item: item[1], reverse=True)` : trie un dictionnaire par valeur.
- Fonction passée en paramètre (`plot_func` dans `plot_grid`) : factorise la grille, seul le dessin change.
- **Closure** : `plot_overlay`, définie dans `main`, utilise `df_train` sans le recevoir en paramètre.
- `{col:<15}` : largeur fixe pour aligner des colonnes (mieux que `\t`).
- `flatten()` retourne une copie : il faut réassigner.

## Questions de soutenance

| question | réponse courte |
|---|---|
| ex00 : que montre la couleur ? | si la feature sépare les Jedi des Sith |
| ex01 : une corrélation de 0 veut dire aucun lien ? | non, aucun lien linéaire |
| ex01 : et avec `Sith=1` ? | tous les signes s'inversent |
| ex02 : pourquoi ces paires ? | les plus et les moins liées à `knight` |
| ex03 : la standardisation change la forme ? | non, seulement l'échelle |
| ex03 vs ex04 : laquelle choisir ? | z-score en général, min-max si on veut des bornes |
| ex05 : pourquoi `stratify` ? | éviter un déséquilibre de classes par hasard |
| ex05 : à quoi sert la validation ? | estimer le score sans toucher au test |

## Liens

- [seaborn histplot](https://seaborn.pydata.org/generated/seaborn.histplot.html)
- [pandas corr](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.corr.html)
- [matplotlib scatter](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.scatter.html)
- [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
- [MinMaxScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html)
- [train_test_split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html)