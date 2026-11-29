# CreditWise: Predicting Creditworthiness with Machine Learning

CS3244 Machine Learning · Project Group 16 (PG-16)

We predict whether a credit-card applicant will become a **bad** customer (60 or more days past due within their first 12 months on book) from information available at application time. We compare ten models under one evaluation protocol and select one with a rule fixed in advance.

## Contents of the submission

| File | What it is |
|---|---|
| `PG-16.mp4` | Presentation video (15 minutes or less) |
| `credit_approval.ipynb` | The full project notebook with all outputs (code, results, write-up and references) |
| `credit_approval.html` | The same notebook as a web page, readable without Python |
| `requirements.txt` | Exact package versions used for the final run |
| `README.pdf` | This file |
| `Statement_of_Independent_Work.pdf` | Declaration of original work and acknowledgements |

## The project in brief

- **Data:** Kaggle *Credit Card Approval Prediction* [1]: 438,557 applications and 1,048,575 monthly repayment records. The dataset gives no label, so we build one (see the notebook's labelling section). That leaves 24,634 labelled applicants, of whom 438 (1.78%) are bad.
- **Split:** 80/20, stratified by the label and **grouped by identical profile**, because the 24,634 applicants form only 7,972 distinct profiles. Training: 19,708 rows (351 bad). Test: 4,926 rows (87 bad).
- **No resampling.** Class imbalance is handled by tuning thresholds and testing class weights, not by SMOTE or undersampling.
- **Models:** k-nearest neighbours, decision tree, regularised logistic regression (baseline), Naive Bayes, linear and RBF SVM, random forest, XGBoost, CatBoost and a multilayer perceptron.
- **Protocol:**
  - every model is tuned by **average precision (AP)** on the same 5 grouped, stratified folds;
  - each model's threshold maximises **F2** on out-of-fold predictions;
  - the model with the highest out-of-fold F2 is selected, retrained on the full training set and scored on the test set.

## Main results

| | Cross-validation (training) | Test |
|---|---|---|
| Selected model | Random forest: out-of-fold F2 **0.171**, CV AP 0.134 | AP **0.215** (95% interval 0.121–0.341), F2 0.247, 24 of 87 bad applicants caught |
| Baselines | Logistic regression: F2 0.136, CV AP 0.089 · no skill: F2 0.083, AP 0.018 | No skill: AP 0.018 |

Key findings:

- **Random forest is effectively tied with CatBoost and the MLP.** Its lead (F2 0.171 vs 0.168 and 0.161) is within fold-to-fold variation.
- **49 applicants with self-contradicting fields (46 bad) supply most of the measured skill.** Without them, the selected model's test AP falls to 0.055 (no skill 0.015).
- **Explanations:** SHAP and permutation importance show the model relies most on household size, family status and income type, and also on gender, which is discussed as a fairness concern.

The notebook's Conclusion section covers the full discussion, limitations and future work.

## How to run

**Requirements:** Python 3.12 and an internet connection (the data is downloaded automatically). Tested on macOS (Apple M2 Pro, 10 cores).

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook credit_approval.ipynb
```

Then choose **Kernel → Restart & Run All**.

- **Data:** the notebook downloads the dataset with `kagglehub` (`rikdifos/credit-card-approval-prediction`) on first run. No manual download or Kaggle account is needed for this public dataset. The CSV files (about 70 MB) are therefore not included.
- **Packages:** the first code cell also runs `%pip install` for the main packages, so the notebook works in a fresh environment such as Google Colab. `requirements.txt` pins the exact versions of the final run: Python 3.12.13, numpy 2.3.5, pandas 2.3.3, scikit-learn 1.9.1, xgboost 3.4.1, catboost 1.2.10, torch 2.14.1, shap 0.54.1, mixed-naive-bayes 0.0.3.
- **Runtime:** about **1 hour 45 minutes** for a full run on the machine above. Most of that is the CatBoost grid search (about 1 hour, 512 settings) and the MLP search (about 12 minutes). Keep the computer awake during the run.
- **Reproducibility:** all randomness uses seed 42 (data split, folds, models, MLP initialisation and batches). Re-running gives the same results.
- **macOS note:** PyTorch is set to a single thread, because PyTorch can freeze when XGBoost and CatBoost are loaded in the same process.

## Notebook structure

| Section | Contents |
|---|---|
| Introduction and methodology | Motivation, problem statement, related work, what the project adds, the evaluation protocol |
| Data | Loading, label construction, grouped train/test split, EDA, cleaning, feature engineering, bad rate by feature, contradictory records |
| Resample or not? | Why the class balance is kept |
| Models (one section each) | About the model, preprocessing, baseline, hyperparameter tuning by AP, threshold by F2, results |
| Compare models | All ten models on the same folds, with and without the contradictory records |
| Robustness checks | Per-fold scores of the top three, a stricter grouping, training-fold importance |
| Retrain and test | Test AP with bootstrap interval, F2, confusion matrix, cost and calibration |
| Conclusion | Permutation importance, SHAP (including gender and three individual applicants), error analysis, discussion, limitations, future work |
| References | 42 references, cited in the text |

## Team

| Member | Part |
|---|---|
| Yu Yun | Motivation, problem statement, dataset; logistic regression |
| Eugene | Labelling, grouped split, EDA; Naive Bayes |
| Yan Zu | Data cleaning, feature engineering, resampling decision; random forest, XGBoost, CatBoost |
| Shao En | Candidate models; KNN; decision tree |
| Yizhen | SVM; model comparison; conclusion |
| Antor | MLP; final model, explanations and error analysis |

## References

1. rikdifos. (2020). *Credit Card Approval Prediction* [Dataset]. Kaggle. https://www.kaggle.com/datasets/rikdifos/credit-card-approval-prediction
2. Lessmann, S., Baesens, B., Seow, H.-V., & Thomas, L. C. (2015). Benchmarking state-of-the-art classification algorithms for credit scoring: An update of research. *European Journal of Operational Research, 247*(1), 124-136.
3. van den Goorbergh, R., van Smeden, M., Timmerman, D., & Van Calster, B. (2022). The harm of class imbalance corrections for risk prediction models. *Journal of the American Medical Informatics Association, 29*(9), 1525-1534.
4. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems, 30*.

The notebook's References section has the full list of 42 sources.
