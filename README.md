# Core Body Temperature Sleep Staging

This repository contains cleaned Python code for predicting sleep stages from core body temperature rhythm.

The original notebooks were reviewed and consolidated into a reusable script:

- male notebook: `男-随机森林-核心体温-睡眠深度.ipynb`
- female notebook: `女-随机森林-核心体温-睡眠深度.ipynb`

## Model

The model uses a random forest classifier with two input features:

- `Time`
- `CBT`

The target variable is:

- `Sleep Depth`

Sleep stages are treated as four classes: `1`, `2`, `3`, and `4`.

## Repository Structure

- `src/sleep_stage_random_forest.py`: train, evaluate, save, and use random forest sleep staging models
- `docs/code_audit.md`: review notes for the original notebooks
- `docs/model_inventory.md`: model-file metadata and upload guidance
- `data/processed/`: local training data, ignored by Git
- `models/`: local trained models, ignored by Git
- `figures/`: generated plots, ignored by Git

## Data Policy

Do not upload raw experimental data or trained `.joblib` model files directly to the repository.

Use local files such as:

```text
data/processed/ALLMALE.xlsx
data/processed/AllFEMALE.xlsx
```

## Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Train both models:

```bash
python src/sleep_stage_random_forest.py train --sex both
```

Train one model:

```bash
python src/sleep_stage_random_forest.py train --sex male
python src/sleep_stage_random_forest.py train --sex female
```

Use a saved model for prediction:

```bash
python src/sleep_stage_random_forest.py predict --model models/male_random_forest_model.joblib --time 1.5 --cbt 36.57
```

## Notes

The original `.joblib` files are larger than 50 MB each. For public sharing, prefer GitHub Releases or Git LFS rather than committing them directly to Git.
