# Week 6 interpretation - personalisation of the global FedAvg model (WISDM)

**Setting (frozen on validation users before any test query score):** `lr0.01_e3` - learning rate 0.01,
3 local epoch(s), SGD without momentum, batch 64, starting from a fresh copy of
`fedavg_selected.pt` (fedavg_E3, round 98) for every user. Support = first
20% of every recording by source time, query = the rest; boundary-crossing windows purged.
Scores are per-user query Macro F1 over all 18 labels (`zero_division=0`); summaries are unweighted means over users.

| split | users | mean_query_macro_f1_before | mean_query_macro_f1_after | mean_user_change | users_improved | users_worse | users_unchanged |
|---|---|---|---|---|---|---|---|
| test | 10 | 0.4969 | 0.5068 | 0.0099 | 9 | 1 | 0 |
| validation | 10 | 0.5453 | 0.5536 | 0.0082 | 6 | 2 | 2 |

**Test users** (sorted by change):

| Subject_ID | n_support | n_query | query_macro_f1_before | query_macro_f1_after | change |
|---|---|---|---|---|---|
| 1601 | 54 | 234 | 0.3317 | 0.3572 | 0.0255 |
| 1612 | 54 | 234 | 0.3551 | 0.3739 | 0.0188 |
| 1614 | 54 | 234 | 0.5963 | 0.6090 | 0.0127 |
| 1602 | 53 | 235 | 0.6907 | 0.7026 | 0.0119 |
| 1613 | 54 | 234 | 0.5377 | 0.5466 | 0.0089 |
| 1633 | 54 | 234 | 0.2910 | 0.2996 | 0.0085 |
| 1636 | 54 | 234 | 0.2372 | 0.2438 | 0.0066 |
| 1600 | 54 | 234 | 0.6944 | 0.7001 | 0.0057 |
| 1608 | 54 | 234 | 0.5515 | 0.5562 | 0.0047 |
| 1649 | 52 | 225 | 0.6829 | 0.6785 | -0.0044 |

## Main result
Adapting the frozen global FedAvg model with the setting chosen on validation (lr 0.01, 3 epochs, which is 3 SGD steps on 52-54 support windows) improved query Macro F1 for 9 of the 10 test users and lowered it for 1. The mean per-user change was +0.010 (standard deviation 0.008, range -0.004 to +0.025): mean query Macro F1 rose from 0.497 to 0.507. This matches the validation users (+0.008, 6 better, 2 worse, 2 unchanged), so the direction of the effect held on users who played no part in choosing the setting. The effect is consistent but small: three small SGD steps nudge the global model, they do not transform it, and the absolute level stays low because the global FedAvg model itself was weak (it was still improving at the Week 5 round cap).

## Who improves and who gets worse
The two largest gains were for users with a low starting score: 1601 (0.332 to 0.357, +0.025) and 1612 (0.355 to 0.374, +0.019). The two weakest users gained less (1636: 0.237 to 0.244; 1633: 0.291 to 0.300), so a low starting score alone does not predict a large gain. User 1649 is the only one that got worse (0.683 to 0.679, -0.004); 1649 also has the smallest support and query sets (52 and 225 windows) because of rows excluded in Week 2, although with one user this is an observation, not an explanation. Pooled over all test query windows, the gains came mostly from a few activities (Playing Catch +0.071 recall, Clapping +0.031), while Jogging and Kicking dropped slightly (-0.008). Eating Sandwich stayed at 0.000 recall before and after: three steps cannot repair a class the global model never gets right.

## Support-label cost and activity coverage
Each user had to label 52-54 windows, about 9 minutes of data, i.e. roughly 30 seconds of every one of the 18 activities. The computation is negligible (3 SGD steps, milliseconds), so the real cost is the labelling. Because the support set is the first 20% of every recording, every user's support covered all 18 activities. That is an optimistic assumption: a real user is unlikely to label every activity, and an activity with no support examples cannot be personalised and still counts towards the 18-label Macro F1. Support and query also come from the same recording session, so the query data is close in time to the labelled data; adaptation to a later day, a different watch position or a new environment could look different.

## How this extends the FedAvg workflow
In FedAvg (McMahan et al. 2017, Algorithm 1), ClientUpdate runs local SGD from the current global model on a client's own data and the server averages the results. Personalisation reuses that local step once more, after federated training has finished, for a new user: a fresh copy of the global model is fine-tuned on the user's labelled support data, and the result is kept by that user instead of being sent back and averaged. This is a supervised extension of the FedAvg workflow; it is not something the paper evaluates, and this experiment is not a reproduction of the paper.

## Limitations
Ten test users, one seed and one participant split, and no significance test: a mean change of +0.010 is small compared with the differences between users (test query Macro F1 from 0.24 to 0.69 before adaptation). The candidate set was small and fixed by the protocol; with batch size 64 each local epoch is a single SGD step, so larger learning rates or more steps were never tried. Query-only scores use the later part of each recording and exclude purged windows, so they must not be compared with the Week 5 whole-test scores (for example, the global model's mean test-user query Macro F1 of 0.497 is not the same quantity as its Week 5 mean per-user test Macro F1 of 0.495). Test users were scored once before, in Week 5, on all their windows, but no Week 6 decision used that information: the support fraction and candidates come from the task sheet, and the setting was chosen on validation users only and frozen before any test query window was scored.

## Null or negative results
One test user (1649) got slightly worse, Eating Sandwich was never recognised before or after, and the overall effect is small. These are reported as they are; nothing was changed after the test query scores were seen.
