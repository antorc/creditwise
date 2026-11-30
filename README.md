# CreditWise: Predicting Creditworthiness with Machine Learning

CS3244 Machine Learning · Project Group 16 (PG-16)

This project predicts whether a credit card applicant will become a bad customer, defined as falling 60 or more days past due within the first 12 months on book, using only information available at the time of application. We trained ten models, evaluated them under a single protocol and selected one with a rule fixed in advance.

The executed notebook in `results/` already contains all outputs. To read the results without running any code, open `results/CreditWise.ipynb` on GitHub, or download `results/CreditWise.html` and open it in a web browser.

## Repository contents

| File | Description |
|---|---|
| `credit_approval.ipynb` | Project notebook (code, discussion and references) without outputs; run this one |
| `results/CreditWise.ipynb` | The same notebook from our final run, with all outputs |
| `results/CreditWise.html` | The executed notebook exported as a web page |
| `requirements.txt` | Exact package versions used for the final run |
| `README.md` | This document |

The presentation video and the statement of independent work were submitted separately and are not included here.

## Running the notebook

**Requirements:** Python 3.12 and an internet connection, as the notebook downloads the dataset itself. We tested it on macOS with an Apple M2 Pro (10 cores).

From the repository folder, run:

```bash
python3.12 -m venv .venv          # Windows: py -3.12 -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt notebook
jupyter notebook credit_approval.ipynb
```

In Jupyter, select **Kernel → Restart Kernel and Run All Cells**. Alternatively, open the notebook in VS Code, choose the `.venv` kernel and select **Run All**.

- **Data.** On the first run, the notebook downloads the public Kaggle dataset `rikdifos/credit-card-approval-prediction` with `kagglehub`. No Kaggle account or manual download is needed, which is why the CSV files (about 70 MB) are not included.
- **Packages.** The final run used Python 3.12.13, and `requirements.txt` pins every package to the version used in that run, including numpy 2.3.5, pandas 2.3.3, scikit-learn 1.9.1, xgboost 3.4.1, catboost 1.2.10, torch 2.14.1, shap 0.54.1 and mixed-naive-bayes 0.0.3. The additional `notebook` package installs the Jupyter interface and does not change any pinned version. The first code cell also runs `%pip install` for the main packages, without version numbers, so that the notebook can start in a fresh environment such as Google Colab; however, only the pinned versions have been tested.
- **Runtime.** A full run takes about 2 to 3 hours on our test machine. Most of this time is spent on the CatBoost grid search (512 settings), the random forest search and the MLP search, so please keep the computer awake while it runs.
- **Reproducibility.** All randomness uses seed 42, including the data split, the folds, the models, and the MLP's initial weights and batches. With the versions in `requirements.txt`, a re-run gives the same results.
- **PyTorch threads.** PyTorch is limited to a single thread on all platforms, because on macOS it can freeze when XGBoost and CatBoost are loaded in the same process. The MLP is small enough not to need more.

## Project summary

**Data.** We use the Kaggle *Credit Card Approval Prediction* dataset [1], which contains 438,557 application records and 1,048,575 monthly repayment records. The dataset has no target label, so we constructed one from the repayment history (see the notebook's labelling section). This leaves 24,634 labelled applicants, of whom 438 (1.78%) are bad.

**Train/test split.** The 24,634 applicants contain only 7,972 distinct profiles. If an identical profile appeared in both the training and the test data, the test score would partly reward memorisation. We therefore split the data 80/20, keeping identical profiles on the same side and stratifying by label: 19,708 training rows (351 bad) and 4,926 test rows (87 bad).

**Class imbalance.** We did not resample the data, because corrections such as SMOTE and undersampling tend to distort predicted probabilities without improving how well a model ranks applicants [3]. Instead, each model's decision threshold is tuned, and class weights are tested for several models.

**Models.** k-nearest neighbours, decision tree, regularised logistic regression, Naive Bayes, linear and RBF support vector machines, random forest, XGBoost, CatBoost and a multilayer perceptron (MLP). Logistic regression, the industry standard in credit scoring, is the baseline, and random forest is the benchmark recommended by Lessmann et al. [2].

**Evaluation protocol.** Every model is tuned by average precision (AP) on the same five grouped, stratified folds of the training set. Its decision threshold is then set to maximise F2 on its out-of-fold predictions. F2 weights recall more heavily than precision, because missing a bad applicant is more costly than flagging a good one. The model with the highest out-of-fold F2 is retrained on the full training set, and only that model is evaluated on the test set.

## Results

| | Cross-validation (training set) | Test set |
|---|---|---|
| Random forest (selected) | F2 0.171, AP 0.134 | AP 0.215 (95% interval 0.121–0.341), F2 0.247; 24 of 87 bad applicants caught |
| Logistic regression (baseline) | F2 0.136, AP 0.089 | Not evaluated |
| No skill | F2 0.083, AP 0.018 | AP 0.018 |

Cross-validation F2 values are computed from out-of-fold predictions.

- **The selection margin is small.** Random forest's out-of-fold F2 of 0.171 is only slightly ahead of CatBoost (0.168) and the MLP (0.161), and the gap is smaller than the variation between folds. CatBoost has the highest cross-validated AP (0.150), and under a stricter grouping of near-identical applicants, random forest falls from first to fourth on out-of-fold F2.
- **Contradictory records account for much of the measured skill.** 49 applicants have fields that contradict each other, for example a married applicant with no other adult in the household, and 46 of them are bad. All 13 such applicants in the test set are bad and flagged by the model, making up 13 of the 24 bad applicants it catches. Without them, test AP falls from 0.215 to 0.055, against a no-skill level of 0.015.
- **Explanations.** Permutation importance and SHAP [4] agree that the model's three most influential features are the number of adults in the household, family status and income type. The model also relies on gender, which we discuss as a fairness concern.

The notebook's conclusion covers the full discussion, limitations and future work.

## Notebook structure

| Section | Contents |
|---|---|
| Introduction and methodology | Motivation, problem statement, related work, contribution and evaluation protocol |
| Data | Loading, label construction, grouped train/test split, exploratory analysis, cleaning, feature engineering, bad rate by feature and contradictory records |
| Resample or not? | Why the class balance is kept |
| Models (one section each) | How the model works, preprocessing, baseline, tuning by AP, F2 threshold and results |
| Compare models | All ten models on the same folds, with and without the contradictory records |
| Robustness checks | Per-fold scores of the top three models, a stricter grouping and feature importance within the training folds |
| Retrain and test | Test AP with a bootstrap interval, F2, confusion matrix, cost and calibration |
| Conclusion | Permutation importance, SHAP (including gender and three individual applicants), error analysis, discussion, limitations and future work |
| References | The 42 sources cited in the notebook |

## Team

| Member | Contribution |
|---|---|
| Yu Yun | Motivation, problem statement and dataset; logistic regression |
| Eugene | Labelling, grouped split and exploratory analysis; Naive Bayes |
| Yan Zu | Data cleaning, feature engineering and the resampling decision; random forest, XGBoost and CatBoost |
| Shao En | Candidate models; k-nearest neighbours and decision tree |
| Yizhen | Support vector machines; model comparison; conclusion |
| Antor | MLP; final model, explanations and error analysis |

## References

1. rikdifos. (2020). *Credit Card Approval Prediction* [Dataset]. Kaggle. https://www.kaggle.com/datasets/rikdifos/credit-card-approval-prediction
2. Lessmann, S., Baesens, B., Seow, H.-V., & Thomas, L. C. (2015). Benchmarking state-of-the-art classification algorithms for credit scoring: An update of research. *European Journal of Operational Research, 247*(1), 124–136. https://doi.org/10.1016/j.ejor.2015.05.030
3. van den Goorbergh, R., van Smeden, M., Timmerman, D., & Van Calster, B. (2022). The harm of class imbalance corrections for risk prediction models: Illustration and simulation using logistic regression. *Journal of the American Medical Informatics Association, 29*(9), 1525–1534. https://doi.org/10.1093/jamia/ocac093
4. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems, 30*, 4765–4774. https://arxiv.org/abs/1705.07874

The full list of 42 references is given at the end of the notebook.
