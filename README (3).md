# Customer Transaction Prediction

## Project Overview

This project uses machine learning classification techniques to predict whether a customer will make a transaction in the future.

The project is based on the **PRCP-1003 – Customer Transaction Prediction** project brief. The dataset contains anonymized numerical features, so the feature names do not describe specific customer attributes.

## Problem Statement

Build and evaluate classification models that predict the target variable:

- 0 – Customer will not make a transaction.

- 1 – Customer will make a transaction.

The goal is to identify likely future transacting customers and compare models to recommend a suitable candidate for further production validation.

## Dataset

The supplied training dataset contains:

- ID_code: Customer identifier.

- target: Binary target variable (0 or 1).

- var_0 to var_199: 200 anonymized numerical features.

- **Rows:** 200,000.

- **Columns:** 202, including the identifier and target.

The observed target distribution in the dataset was:

| Target | Meaning        | Count   | Approx. percentage |
|--------|----------------|---------|--------------------|
| 0      | No transaction | 179,902 | 89.95%             |
| 1      | Transaction    | 20,098  | 10.05%             |

The target is imbalanced, so accuracy alone is not sufficient for evaluating the models.

### Dataset source

The project dataset is provided through the PRCP-1003 project brief. The download link included in the brief is:

[Download project dataset (ZIP)](https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/PRCP-1003-CustTransPred.zip)

Place the extracted CSV file in the project folder before running the notebook. Do not upload private or restricted dataset files to a public repository unless you have permission to share them.

## Tools and Libraries

- Python

- Jupyter Notebook

- Pandas and NumPy – data loading and manipulation

- Matplotlib and Seaborn – visualizations

- Scikit-learn – preprocessing, model training, tuning and evaluation

- XGBoost – gradient-boosted tree model

- LightGBM – gradient-boosted tree model

- CatBoost – gradient-boosted tree model

- Joblib – saving and loading the trained model

## Project Workflow

1.  Import the required Python libraries.

2.  Load the CSV dataset and inspect its shape, columns, data types and summary statistics.

3.  Check data quality, including missing values and duplicate rows.

4.  Separate the input features (X) and target (y). The identifier ID_code is excluded from model features.

5.  Split the labelled data into training and test sets using an 80:20 split and stratify=y to preserve the target-class proportions.

6.  Check preprocessing requirements. Scale features for scale-sensitive models such as Logistic Regression; tree-based models generally do not require scaling.

7.  Address class imbalance where appropriate, using techniques such as class weighting. Any resampling must be applied only to training data, never to the test data.

8.  Train and compare classification models.

9.  Evaluate models using multiple metrics and diagnostic plots.

10. Tune model hyperparameters using cross-validation on the training data.

11. Select an appropriate classification threshold based on the business objective and validation results.

12. Save the selected model and its expected feature names with Joblib.

## Machine Learning Models

The project workflow evaluates the following classifiers:

1.  Logistic Regression

2.  Decision Tree

3.  Random Forest

4.  Gradient Boosting

5.  XGBoost

6.  LightGBM

7.  CatBoost

The tuned Random Forest model is also considered through RandomizedSearchCV. The final model should be chosen only after reviewing the actual comparison results; it should not be assumed to be the winner in advance.

## Evaluation Metrics

Because the positive class (transaction) represents approximately 10% of the data, the project uses more than accuracy:

- **Accuracy:** Overall proportion of correct predictions.

- **Precision:** Of the customers predicted to transact, the proportion who actually transact.

- **Recall:** Of the customers who actually transact, the proportion identified by the model.

- **F1 Score:** Harmonic mean of precision and recall.

- **ROC AUC:** Measures how well the model separates the two classes across thresholds.

- **PR AUC / Average Precision:** Summarizes the precision-recall performance and is especially informative for an imbalanced target.

- **Confusion Matrix:** Shows true negatives, false positives, false negatives and true positives.

The preferred metric and classification threshold should reflect the business trade-off between missing potential transacting customers and incorrectly targeting customers who will not transact.

## Model Comparison Results

The following results are the model-comparison scores reported from the current notebook evaluation. Metrics are shown as decimals on a 0–1 scale.

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC | PR AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.7834 | 0.2865 | 0.7754 | 0.4184 | 0.8599 | 0.5004 |
| Decision Tree | 0.7272 | 0.1746 | 0.4597 | 0.2530 | 0.6332 | 0.1750 |
| Random Forest | 0.8995 | 0.0000 | 0.0000 | 0.0000 | 0.7791 | 0.2999 |
| Gradient Boosting | 0.9019 | 0.8593 | 0.0289 | 0.0558 | 0.8298 | 0.4260 |
| XGBoost | 0.8418 | 0.3541 | 0.6963 | 0.4695 | 0.8678 | 0.5244 |
| LightGBM | 0.8341 | 0.3487 | 0.7498 | **0.4760** | **0.8814** | **0.5587** |
| CatBoost | 0.8197 | 0.3281 | **0.7577** | 0.4579 | 0.8747 | 0.5439 |
| Tuned Random Forest | 0.7442 | 0.2228 | 0.6209 | 0.3279 | 0.7619 | 0.2995 |

### Model Selection and Interpretation

- **Current leading candidate: LightGBM.** It has the highest F1 score (0.4760), ROC AUC (0.8814), and PR AUC (0.5587) among the models in this comparison.

- **Logistic Regression** has the highest recall overall (0.7754). Among LightGBM, CatBoost, and XGBoost, **CatBoost** has the highest recall (0.7577).

- **XGBoost** has the highest precision among LightGBM, CatBoost, and XGBoost (0.3541).

- Random Forest and Gradient Boosting have high accuracy but extremely low positive-class recall (0.0000 and 0.0289). Their accuracy is therefore misleading for the project's imbalanced target.

- **Conclusion:** LightGBM is the strongest current overall candidate when balancing precision and recall using F1 and PR AUC. It is not yet a confirmed production model. Tune its classification threshold using validation data, then evaluate the chosen threshold once on an untouched test set. Confirm that every model was evaluated on the same split and preprocessing protocol before finalizing the comparison.

### Selected Model

- **Current leading candidate:** LightGBM.

- **Reason:** Highest reported F1 score (0.4760), ROC AUC (0.8814), and PR AUC (0.5587) in the current comparison.

- **Threshold:** Not yet finalized; select it using validation data according to the business cost of false positives and false negatives.

- **Production status:** Requires threshold validation and evaluation on an untouched, representative test/independent dataset before deployment.

## Model Saving and Loading

The selected trained model can be saved with Joblib so it can be loaded later without retraining. The saved artifact should include the model and the ordered feature names expected during prediction.

Example:

```python
import joblib

model_artifact = {
    "model": best_model,
    "feature_names": list(X_train.columns)
}

joblib.dump(model_artifact, "customer_transaction_model.pkl")

loaded_artifact = joblib.load("customer_transaction_model.pkl")
loaded_model = loaded_artifact["model"]
feature_names = loaded_artifact["feature_names"]
```

For new data, apply the same required preprocessing used during training and supply the features in the saved order.

Do not include ID_code as a model feature.

## How to Run the Project

1.  Clone or download this repository.

2.  Create and activate a Python environment (recommended).

3.  Install the required packages:

    ```bash
    pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm catboost joblib jupyter
    ```

4.  Place the dataset CSV in the project folder and update the notebook's file path if necessary.

5.  Start Jupyter:

    ```bash
    jupyter notebook
    ```

6.  Open the project notebook and run the cells in order.

*Note: Package versions and hardware can affect runtime. Training ensemble models and running cross-validation on this dataset may require substantial CPU time and memory.*

## Project Structure

A suggested repository structure is:

```text
customer-transaction-prediction/
├── README.md
├── customer_prediction.ipynb
├── customer_transaction_model.pkl   # Optional; include only if appropriate to share
└── data/
    └── train.csv                    # Keep out of public Git if sharing is restricted
```

## Challenges and Considerations

- **Class imbalance:** The positive class is much smaller than the negative class. Review precision, recall, F1 and PR AUC instead of relying only on accuracy.

- **Anonymized features:** The feature names do not provide business descriptions, which limits feature-level interpretation.

- **Model comparison:** Compare models using consistent splits and evaluation metrics.

- **Data leakage:** Fit preprocessing steps only on training data. Apply any resampling only to training data. Keep a final holdout set untouched during tuning and threshold selection.

- **Production readiness:** Before deployment, evaluate the selected model on a genuinely independent dataset, check prediction-time data quality, and monitor performance over time.

## Conclusion

This project develops a machine learning workflow for predicting future customer transactions and compares multiple classification algorithms. The final production candidate must be selected after reviewing the measured model results and business requirements. Further validation on independent, representative data is required before deployment.

## Author

K Lakshmi Gayathri
