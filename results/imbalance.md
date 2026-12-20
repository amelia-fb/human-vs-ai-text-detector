| data   | model                         |   human_f1 |   macro_f1 |   human_pr_auc |   secs |
|:-------|:------------------------------|-----------:|-----------:|---------------:|-------:|
| 95/5   | BoW + none                    |      0.746 |      0.868 |          0.928 |    1.6 |
| 95/5   | BoW + class weights           |      0.854 |      0.923 |          0.924 |    1.4 |
| 95/5   | BoW + random undersampling    |      0.514 |      0.733 |          0.787 |    1.4 |
| 95/5   | BoW + random oversampling     |      0.866 |      0.93  |          0.928 |    1.5 |
| 95/5   | BoW + SMOTE                   |      0.764 |      0.877 |          0.872 |    1.5 |
| 95/5   | TF-IDF + none                 |      0     |      0.487 |          0.856 |    1.4 |
| 95/5   | TF-IDF + class weights        |      0.797 |      0.894 |          0.894 |    1.4 |
| 95/5   | TF-IDF + random undersampling |      0.521 |      0.737 |          0.769 |    1.4 |
| 95/5   | TF-IDF + random oversampling  |      0.789 |      0.89  |          0.904 |    1.4 |
| 95/5   | TF-IDF + SMOTE                |      0.764 |      0.877 |          0.888 |    1.5 |
