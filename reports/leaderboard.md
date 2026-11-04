# Leaderboard

Selected on the validation split. Metrics on the held-out test split.

| Model | ROC-AUC | PR-AUC | Recall @ phishing thr. | FPR @ phishing thr. | Recall @ suspicious thr. | FPR @ suspicious thr. | Brier | Fit (s) |
|---|---|---|---|---|---|---|---|---|
| ensemble 🏆 | 0.9997 | 0.9998 | 0.9913 | 0.0054 | 0.9985 | 0.0272 | 0.0057 | 0.0 |
| logreg | 0.9996 | 0.9997 | 0.9861 | 0.0048 | 0.9977 | 0.0252 | 0.0066 | 107.8 |
| lightgbm | 0.9996 | 0.9997 | 0.9845 | 0.0038 | 0.9979 | 0.0271 | 0.0062 | 109.7 |
| naive_bayes | 0.9982 | 0.9983 | 0.9641 | 0.0071 | 0.9936 | 0.0316 | 0.0198 | 16.3 |

## Cross-corpus (leave-one-source-out, model: logreg)

| Held-out corpus | n | ROC-AUC | Recall @ phishing thr. | FPR @ phishing thr. |
|---|---|---|---|---|
| ceas_08 | 38754 | 0.7673 | 0.9996 | 0.9162 |
| enron | 29379 | 0.9125 | 0.7907 | 0.1504 |
| ling | 2856 | 0.9783 | 0.7904 | 0.0204 |
| nazario | 1548 | n/a | 0.3669 | n/a |
| nigerian_fraud | 3271 | n/a | 0.9327 | n/a |
