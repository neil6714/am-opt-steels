| dataset   | target   | scheme   | tier                   | model        |    n |   RMSE |   RMSE_fold_sd |    MAE |     R2 |   R2_fold_sd |   Spearman_rho |   NLPD |   PICP_95 |   MPIW_95 |
|:----------|:---------|:---------|:-----------------------|:-------------|-----:|-------:|---------------:|-------:|-------:|-------------:|---------------:|-------:|----------:|----------:|
| density   | RD_pct   | kfold    | A_VED_only             | SingleTaskGP | 1554 | 4.9325 |         0.2877 | 3.0565 | 0.1991 |       0.0747 |         0.232  | 3.0161 |    0.9434 |   19.2793 |
| density   | RD_pct   | kfold    | A_VED_only             | XGBoost      | 1554 | 5.1104 |         0.1854 | 3.0856 | 0.1402 |       0.1097 |         0.3236 | 3.063  |    0.953  |   22.2268 |
| density   | RD_pct   | kfold    | A_VED_only             | RandomForest | 1554 | 5.431  |         0.5947 | 3.1419 | 0.029  |       0.212  |         0.3565 | 3.1201 |    0.9472 |   21.3849 |
| density   | RD_pct   | kfold    | A_VED_only             | Ridge        | 1554 | 5.5092 |         0.5229 | 3.4352 | 0.0008 |       0.0055 |        -0.0271 | 3.1377 |    0.9575 |   23.0896 |
| density   | RD_pct   | kfold    | B_Process              | XGBoost      | 1554 | 3.7355 |         0.3058 | 2.0435 | 0.5406 |       0.0777 |         0.6572 | 2.7561 |    0.9517 |   15.4967 |
| density   | RD_pct   | kfold    | B_Process              | RandomForest | 1554 | 3.7532 |         0.1415 | 1.9731 | 0.5363 |       0.0679 |         0.6923 | 2.7683 |    0.955  |   17.0925 |
| density   | RD_pct   | kfold    | B_Process              | SingleTaskGP | 1554 | 3.907  |         0.3324 | 2.0636 | 0.4975 |       0.1352 |         0.632  | 2.7373 |    0.9363 |   14.1813 |
| density   | RD_pct   | kfold    | B_Process              | Ridge        | 1554 | 5.3167 |         0.4717 | 3.3311 | 0.0694 |       0.024  |         0.2945 | 3.1146 |    0.9595 |   23.1806 |
| density   | RD_pct   | kfold    | C_Process_Comp         | XGBoost      | 1554 | 3.3685 |         0.1961 | 1.7968 | 0.6265 |       0.0648 |         0.7264 | 2.6506 |    0.9543 |   14.2134 |
| density   | RD_pct   | kfold    | C_Process_Comp         | SingleTaskGP | 1554 | 3.4874 |         0.423  | 1.7697 | 0.5996 |       0.1419 |         0.7249 | 2.6369 |    0.9408 |   12.8665 |
| density   | RD_pct   | kfold    | C_Process_Comp         | RandomForest | 1554 | 3.5471 |         0.1746 | 1.8244 | 0.5858 |       0.0689 |         0.7424 | 2.7163 |    0.9582 |   16.6916 |
| density   | RD_pct   | kfold    | C_Process_Comp         | Ridge        | 1554 | 5.1644 |         0.4655 | 3.2229 | 0.122  |       0.0339 |         0.3633 | 3.0933 |    0.9627 |   22.6172 |
| density   | RD_pct   | kfold    | D_Process_Comp_Context | SingleTaskGP | 1554 | 2.2972 |         0.2268 | 1.2022 | 0.8263 |       0.0612 |         0.8421 | 2.1234 |    0.9402 |    8.3518 |
| density   | RD_pct   | kfold    | D_Process_Comp_Context | XGBoost      | 1554 | 2.7476 |         0.287  | 1.4424 | 0.7515 |       0.0742 |         0.812  | 2.4471 |    0.9472 |   11.5024 |
| density   | RD_pct   | kfold    | D_Process_Comp_Context | RandomForest | 1554 | 2.9958 |         0.15   | 1.5078 | 0.7045 |       0.0614 |         0.8074 | 2.5256 |    0.9517 |   12.8228 |
| density   | RD_pct   | kfold    | D_Process_Comp_Context | Ridge        | 1554 | 4.8263 |         0.4454 | 3.032  | 0.2332 |       0.0213 |         0.4257 | 3.0021 |    0.9588 |   18.5332 |
