# Model Inventory

Two trained random forest model files were provided from a temporary WinRAR extraction folder:

```text
C:\Users\96107\AppData\Local\Temp\Rar$DRa10812.33177\Model\femalerandom_forest_model.joblib
C:\Users\96107\AppData\Local\Temp\Rar$DRa10812.33177\Model\malerandom_forest_model.joblib
```

## Files

| File | Size | SHA256 |
|---|---:|---|
| `femalerandom_forest_model.joblib` | 60,270,953 bytes | `A479DE58D2E9C81D13196F672A863F1DB362E732A7BC2B465656692758C49AEA` |
| `malerandom_forest_model.joblib` | 55,423,913 bytes | `E450C2059E77FAA54DF0BFA082851ACBEA34DAAF8DA3E953BAA8CC0B5BAA66DF` |

## Upload Guidance

Do not commit these `.joblib` files directly to a standard GitHub repository.

Reasons:

- Each file is larger than 50 MB, which GitHub warns against.
- Binary model files make the repository heavy and hard to diff.
- Joblib/pickle files are Python-version and scikit-learn-version sensitive.

Recommended options:

- Attach trained models to a GitHub Release.
- Use Git LFS if model files must be versioned with the repository.
- Re-train models from local data using `src/sleep_stage_random_forest.py`.

## Version Note

The reviewed notebook showed an `InconsistentVersionWarning` when loading a saved model:

```text
Trying to unpickle estimator RandomForestClassifier from version 1.6.1 when using version 1.7.0.
```

Keep the training environment documented when sharing model files.
