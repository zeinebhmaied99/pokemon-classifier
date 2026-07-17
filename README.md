## Data cleaning decisions

- The dataset contains 200 rows and 13 columns.
- No duplicate rows were found.
- The target column `primary_type` had no missing values.
- The only missing values were in `secondary_type`.
- Missing `secondary_type` values were replaced with `None`, because many Pokémon naturally have only one type.
- No numeric values were missing, so no numeric imputation was necessary.
- Outliers were kept because unusually high statistics may represent powerful or legendary Pokémon rather than data errors.


## Model selection

Two classifiers were compared: Logistic Regression and Random Forest.

Logistic Regression achieved the highest macro F1-score, around 0.36, while Random Forest achieved around 0.29. Therefore, Logistic Regression was selected for deployment.

The overall performance is modest because Pokémon types often share similar base statistics, so the classes are difficult to separate using numeric stats alone.