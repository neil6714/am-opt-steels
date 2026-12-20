| dataset   | target   | scheme   | tier                   | model        |    n |   RMSE |   RMSE_fold_sd |    MAE |     R2 |   R2_fold_sd |   Spearman_rho |   NLPD |   PICP_95 |   MPIW_95 |
|:----------|:---------|:---------|:-----------------------|:-------------|-----:|-------:|---------------:|-------:|-------:|-------------:|---------------:|-------:|----------:|----------:|
| density   | RD_pct   | kfold    | A_VED_only             | SingleTaskGP | 1579 | 4.9403 |         0.4907 | 3.1    | 0.1878 |       0.117  |         0.2226 | 3.0265 |    0.9455 |   20.2177 |
| density   | RD_pct   | kfold    | A_VED_only             | XGBoost      | 1579 | 5.0813 |         0.5031 | 3.0221 | 0.1408 |       0.1143 |         0.3124 | 3.0549 |    0.9481 |   20.6546 |
| density   | RD_pct   | kfold    | A_VED_only             | RandomForest | 1579 | 5.319  |         0.4266 | 2.9938 | 0.0586 |       0.1603 |         0.3659 | 3.107  |    0.9614 |   24.0524 |
| density   | RD_pct   | kfold    | A_VED_only             | Ridge        | 1579 | 5.4759 |         0.7119 | 3.4077 | 0.0022 |       0.0011 |         0.03   | 3.2346 |    0.9493 |   21.8501 |
| density   | RD_pct   | kfold    | B_Process              | RandomForest | 1579 | 3.8145 |         0.4937 | 1.8555 | 0.5158 |       0.0897 |         0.735  | 2.806  |    0.9449 |   14.1495 |
| density   | RD_pct   | kfold    | B_Process              | XGBoost      | 1579 | 3.861  |         0.4354 | 2.0254 | 0.5039 |       0.0714 |         0.6811 | 2.8095 |    0.9449 |   14.5021 |
| density   | RD_pct   | kfold    | B_Process              | SingleTaskGP | 1579 | 4.138  |         0.5685 | 2.2975 | 0.4302 |       0.0761 |         0.5581 | 2.8029 |    0.9373 |   15.0371 |
| density   | RD_pct   | kfold    | B_Process              | Ridge        | 1579 | 5.274  |         0.7081 | 3.28   | 0.0744 |       0.0138 |         0.2919 | 3.2756 |    0.9462 |   20.7526 |
| density   | RD_pct   | kfold    | C_Process_Comp         | RandomForest | 1579 | 3.5435 |         0.3867 | 1.7075 | 0.5822 |       0.0858 |         0.784  | 2.6964 |    0.9455 |   13.8554 |
| density   | RD_pct   | kfold    | C_Process_Comp         | XGBoost      | 1579 | 3.6002 |         0.3755 | 1.8034 | 0.5687 |       0.0863 |         0.7444 | 2.7171 |    0.95   |   14.1902 |
| density   | RD_pct   | kfold    | C_Process_Comp         | SingleTaskGP | 1579 | 3.8615 |         0.4194 | 2.0801 | 0.5038 |       0.0559 |         0.6397 | 2.7557 |    0.9474 |   14.5396 |
| density   | RD_pct   | kfold    | C_Process_Comp         | Ridge        | 1579 | 5.1645 |         0.7262 | 3.1717 | 0.1124 |       0.0267 |         0.3493 | 3.2036 |    0.9538 |   20.446  |
| density   | RD_pct   | kfold    | D_Process_Comp_Context | XGBoost      | 1579 | 2.723  |         0.2966 | 1.3788 | 0.7533 |       0.0363 |         0.822  | 2.4692 |    0.9506 |   11.5862 |
| density   | RD_pct   | kfold    | D_Process_Comp_Context | RandomForest | 1579 | 2.9435 |         0.3822 | 1.3973 | 0.7117 |       0.0397 |         0.8315 | 2.5509 |    0.9468 |   10.8425 |
| density   | RD_pct   | kfold    | D_Process_Comp_Context | SingleTaskGP | 1579 | 3.3121 |         0.3438 | 1.6877 | 0.635  |       0.0506 |         0.7247 | 2.4708 |    0.9291 |   10.3916 |
| density   | RD_pct   | kfold    | D_Process_Comp_Context | Ridge        | 1579 | 4.821  |         0.6061 | 3.0236 | 0.2266 |       0.0442 |         0.4023 | 3.0168 |    0.9525 |   18.0328 |
