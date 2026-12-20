| data     | model                        |   human_f1 |   macro_f1 |   human_pr_auc |   secs |
|:---------|:-----------------------------|-----------:|-----------:|---------------:|-------:|
| balanced | BoW + LR                     |      0.981 |      0.981 |          0.998 |    2.8 |
| balanced | BoW + LR (class-weighted)    |      0.981 |      0.981 |          0.998 |    2.7 |
| balanced | TF-IDF + LR                  |      0.97  |      0.97  |          0.996 |    2.7 |
| balanced | TF-IDF + LR (class-weighted) |      0.97  |      0.97  |          0.996 |    2.6 |
| 95/5     | BoW + LR                     |      0.746 |      0.868 |          0.928 |    1.4 |
| 95/5     | BoW + LR (class-weighted)    |      0.854 |      0.923 |          0.924 |    1.5 |
| 95/5     | TF-IDF + LR                  |      0     |      0.487 |          0.856 |    1.4 |
| 95/5     | TF-IDF + LR (class-weighted) |      0.797 |      0.894 |          0.894 |    1.5 |
