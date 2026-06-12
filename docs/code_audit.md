# Code Audit

Reviewed notebooks:

- `C:\Users\96107\Desktop\男-随机森林-核心体温-睡眠深度.ipynb`
- `C:\Users\96107\Desktop\女-随机森林-核心体温-睡眠深度.ipynb`

## Upload Decision

Do not upload the original notebooks as-is.

Reasons:

- Both notebooks contain only code cells and no explanatory Markdown.
- The male notebook contains several exploratory versions, including random forest, gradient boosting, plotting, and manual hyperparameter cells.
- The female notebook contains training cells plus local package-install and model-loading tests.
- Both notebooks use hard-coded local paths under `C:\Users\96107\Desktop\...` and `D:\...`.
- Outputs include embedded figures and local environment/version warnings.

## Cleaned Code

The upload-ready code is:

- `src/sleep_stage_random_forest.py`

It consolidates the reusable logic into one command-line script for both male and female datasets.

## Model Logic

The cleaned script uses:

- Features: `Time`, `CBT`
- Target: `Sleep Depth`
- Model: `RandomForestClassifier`
- Split: `train_test_split(..., test_size=0.2, random_state=42, stratify=target)`
- Tuning: `GridSearchCV(..., cv=5, scoring="accuracy")`

Parameter grid:

```python
{
    "n_estimators": [50, 100, 200],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 4, 8],
}
```

## Notebook Results Captured During Review

Male random forest, expanded grid:

- Best parameters: `max_depth=20`, `min_samples_leaf=2`, `min_samples_split=2`, `n_estimators=200`
- Accuracy: approximately `0.72`
- Class accuracies: class 1 `0.73`, class 2 `0.61`, class 3 `0.79`, class 4 `0.66`

Female notebook training output was not retained in the notebook, but it uses the same feature set and grid-search structure.

## Data

Local data files found:

- `C:\Users\96107\Desktop\科研论文\体温-睡眠节律\CBT-SLEEP数据整理\ALLMALE.xlsx`
- `C:\Users\96107\Desktop\科研论文\体温-睡眠节律\CBT-SLEEP数据整理\AllFEMALE.xlsx`

These files contain the columns:

- `CBT`
- `Time`
- `Sleep Depth`

They should remain local or be replaced with anonymized sample data.
