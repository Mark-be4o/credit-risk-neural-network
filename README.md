# Credit Risk Neural Network

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-preprocessing-F7931E?logo=scikit-learn&logoColor=white)

Multiclass credit score prediction (Poor / Standard / Good) with a Keras neural network, built on a messy credit-profile dataset. The notebook covers data-quality repair, feature engineering, a customer-level train/test split, class weighting for the imbalanced target and evaluation with metrics suited to a 3-class problem.

## Highlights

- **Data quality work:** 100,000 rows collapse to **12,500 unique customers** with 8 monthly snapshots each. Stray underscores, placeholder strings and impossible values (e.g. ages of 8,698) are repaired using each customer's own median / mode across their other months.
- **No customer leakage:** the split is done by `Customer_ID` (`GroupShuffleSplit`, 80/20), so no customer appears in both train and test (80,000 train rows, 20,000 test rows, zero customer overlap).
- **Imbalanced target:** Standard 53.2%, Poor 29.0%, Good 17.8%. Balanced class weights are passed to `model.fit`.
- **Test-set results:** accuracy 0.659, balanced accuracy 0.725, macro F1 0.659, macro ROC-AUC (one-vs-rest) 0.861.

## Dataset

Customer credit profiles CSV: 100,000 rows x 28 columns, target `Credit_Score`. The file layout matches the public Kaggle "Credit score classification" data, but the notebook does not record the source, so check it yourself. **The data is not included in this repo.**

## Approach

1. Clean numeric-looking text columns, convert placeholders to missing, and mark out-of-range values as missing.
2. Fill missing values from the same customer's other months (median / mode), interpolate `Credit_History_Age` within each customer's timeline, and one-hot encode the multi-valued `Type_of_Loan`.
3. Drop identifiers, split by customer, then impute / scale / one-hot encode with a `ColumnTransformer` fitted on the training split only (61 features).
4. Train a Dense(128) - Dense(64) - Dense(32) - softmax(3) network with dropout, class weights and early stopping (15% of the training rows used for validation; training stopped after 16 epochs, best validation loss at epoch 6).

## Results

Held-out test set: 20,000 rows from customers not seen in training.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Good | 0.507 | 0.861 | 0.638 | 3,694 |
| Poor | 0.610 | 0.804 | 0.694 | 5,726 |
| Standard | 0.872 | 0.510 | 0.643 | 10,580 |

Overall: accuracy 0.659, balanced accuracy 0.725, macro F1 0.659, weighted F1 0.657, macro ROC-AUC 0.861.

Class weighting lifts recall on Good and Poor but costs precision on those classes, and only about half of true Standard rows are recovered (no unweighted run was done to confirm the weighting is the cause).

## Limitations

- Single architecture, no hyperparameter search and no tree-based baseline for comparison.
- Fallback dataset-wide medians were computed before the split, and Keras `validation_split` is not grouped by customer, so validation curves may be slightly optimistic (the test set is unaffected by the second point).
- Evaluated only on customers with 8 months of history; performance on new customers with little history is unknown.
- Educational project. It is not a credit-decision or underwriting tool.

## Project structure

```
credit-risk-neural-network/
├── credit_risk_neural_network.ipynb
├── requirements.txt
└── README.md
```

## Getting started

```bash
git clone https://github.com/Mark-be4o/credit-risk-neural-network.git
cd credit-risk-neural-network
pip install -r requirements.txt
jupyter notebook
```

**Data.** Download the credit profiles CSV yourself and set `DATA_PATH` in the notebook's data-loading cell (it defaults to `customer_credit_profiles.csv` in the working directory).

## Next steps

- Compare against a gradient-boosted tree baseline (XGBoost / LightGBM).
- Tune architecture and dropout, and run a per-class threshold analysis.
- Add SHAP or permutation feature importance.
- Evaluate on customers with only 1-2 months of history.

## License

MIT, see [LICENSE](LICENSE).

## Author

Mark Ayman · [GitHub](https://github.com/Mark-be4o)
