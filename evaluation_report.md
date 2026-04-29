# Model Evaluation Report

- Selected algorithm: `random_forest`
- Training source: `real dataset from data\real_dataset.csv`
- Training rows: `1678`
- Validation rows: `419`
- Accuracy: `0.647`
- AUC: `0.674`
- Precision: `0.661`
- Recall: `0.679`
- F1 score: `0.670`
- Balanced accuracy: `0.645`
- Decision threshold: `0.50`

## Confusion Matrix

- True positive: `150`
- True negative: `121`
- False positive: `77`
- False negative: `71`

## Cross-Validation Comparison

- Folds: `5`
- Selection metric: `accuracy`

### random_forest

- Mean accuracy: `0.676`
- Mean balanced accuracy: `0.677`
- Mean AUC: `0.695`
- Mean F1 score: `0.685`

### logistic_regression

- Mean accuracy: `0.669`
- Mean balanced accuracy: `0.666`
- Mean AUC: `0.702`
- Mean F1 score: `0.694`

## Feature Order

`age, psaLevel, ipssScore, bmi, nocturia, frequency, streamStrength, familyHistory, diabetes, symptomBurden, metabolicLoad, ageIpssInteraction, psaStreamInteraction`
