# Week 5 interpretation - central vs federated (WISDM watch, accel + gyro)

Test set (frozen before scoring): 3049 windows from 10 users,
sha256 `e619cc79d9d1d197...`. FedAvg candidate chosen on validation only: **fedavg_E3**
(round 98 of 100, lr 0.01). Every row is traceable through `run_configs.json`.

| run_id | method | selected at | val Macro F1 | test Macro F1 | test mean per-user F1 | updates | runtime (s) |
|---|---|---|---|---|---|---|---|
| logreg_central | Logistic regression | converged (lbfgs) | 0.662 | 0.659 | 0.639 | 171 (lbfgs iterations (full-batch)) | 0.7 |
| mlp_central | Central MLP | epoch 39 of 50 | 0.724 | 0.683 | 0.661 | 5,694 (SGD steps (batch 64) to the selected epoch) | 6.3 |
| fedavg_E3 | FedAvg (E=3) | round 98 of 100 | 0.574 | 0.510 | 0.495 | 14,700 (client SGD steps (batch 64) to the selected round; 98 global rounds) | 11.0 |
| fedavg_reassigned | FedAvg (E=3), reassigned clients | round 95 of 100 | 0.573 | 0.509 | 0.494 | 14,250 (client SGD steps (batch 64) to the selected round; 95 global rounds) | 10.5 |

## Main result
On the 10 frozen test users the central MLP scored highest (pooled Macro F1 0.683, mean per-user 0.661), followed by logistic regression (0.659 / 0.639) and FedAvg with 3 local epochs (0.510 / 0.495). The central MLP was better than FedAvg for every one of the 10 test users, and the gap was largest for the weakest users (user 1636: 0.581 central vs 0.237 FedAvg). The ranking is the same as on validation, but all methods lost some score on test: logistic regression 0.003, central MLP 0.041 and FedAvg 0.064 Macro F1. This is a bounded comparison, not an equal-compute one: FedAvg used 14,700 client SGD steps over 98 rounds (10.2 s for the full 100-round run) at lr 0.01, while the central MLP used 5,694 SGD steps (6.4 s for 50 epochs) at a learning rate tuned over 12 values (0.075). FedAvg's best validation round was 98 of 100 and the E=1 candidate peaked at the final round, so FedAvg was still improving when the round cap was reached.

## Client heterogeneity (training clients)
Measured: median label-skew TV 0.011 (max 0.108); median feature between/within ratio
0.072 (max 0.415, `acc_y_mean`). After reassignment: median TV 0.094,
median ratio 0.003.

Client sizes are almost equal (272-308 windows, largest/smallest ratio 1.13), so the size weighting in aggregation changes little here. Label skew is small: the median total-variation distance between a client's class mix and the pooled mix is 0.011, and every client with TV above 0.05 is one of the 7 clients missing one or two activities (maximum 0.108). We therefore do not claim severe label skew. Feature skew is clearer: the ratio of between-client to within-client variance has a median of 0.072 but reaches 0.415 for acc_y_mean and 0.262 for acc_z_mean. Mean accelerometer values mostly reflect how the watch is oriented on the wrist (gravity), which suggests that participants differ more in how they wear the watch and move than in which activities they recorded.

## Controlled client reassignment
Randomly repartitioning the exact same 9,321 training windows into 31 artificial clients with the original sizes (all checks passed: every window exactly once, identical client-slot sampling schedule) removed almost all feature heterogeneity between clients: the median between/within ratio fell from 0.072 to 0.0034 and the maximum from 0.415 to 0.005. Label skew went up instead (median TV 0.011 to 0.094), because real participants recorded an almost perfectly balanced set of activities while random sets of windows do not. FedAvg on the reassigned clients reached validation Macro F1 0.573 (round 95) and test Macro F1 0.509, practically identical to the original clients (0.574 and 0.510). Under this recipe (lr 0.01, 3 local epochs, about 15 local steps per client per round, 10 of 31 clients per round, 100 rounds), changing client composition did not change FedAvg's result, so the gap to central training is not explained by person-level heterogeneity here; it is more consistent with the smaller optimisation budget (low learning rate, model still improving at the round cap). The reassignment is a controlled change of client composition, not perfectly IID data and not a realistic deployment.

## Limitations
One seed and one participant split; with only 10 test users the per-user scores vary widely (central MLP 0.45-0.89), so small differences such as central MLP vs logistic regression (0.024) are uncertain. FedAvg used the protocol learning rate 0.01 while the central MLP was tuned over 12 learning rates, so part of the gap is a tuning difference. The round cap (100) was reached while FedAvg was still improving. The scaler was fitted on pooled training users and FedAvg rounds were selected on a pooled validation set; neither would be available in a real federated system. Training updates are reported in different units (lbfgs iterations, central SGD steps, client SGD steps that run in parallel), and runtimes come from a single-thread simulation on one machine without any network cost. Only one random reassignment was run.

## Null or negative results
Negative for FedAvg: under the frozen protocol it scored clearly below both central baselines on the test users. Null for the reassignment: removing person-level feature heterogeneity did not change FedAvg's validation or test score. The central MLP's validation score dropped more on test (0.041) than logistic regression's (0.003), which suggests that selecting among 12 learning rates on 10 validation users made its validation score somewhat optimistic. These results are reported as they are; no setting was changed after seeing the test scores.
