# Method

This page describes what the code computes. The equations follow the paper; the implementation is in [`sa_agfs/core.py`](../sa_agfs/core.py), [`sa_agfs/selectors.py`](../sa_agfs/selectors.py) and [`sa_agfs/evaluation.py`](../sa_agfs/evaluation.py).

## 1. Units of selection

Every candidate survey question $q$ is a unit. A categorical question is one-hot encoded with an explicit level for missing answers. All importance scores are summed over the dummy columns of the question, so a question is always kept or dropped as a whole. Preprocessing is refitted on the training records of every fit:

- median imputation for numeric questions;
- one-hot encoding for categorical questions.

An answer level that does not occur in the training part is encoded as an all-zero dummy vector.

## 2. Consensus ranking

On a training sample, three rankers score each question:

- the total gain of an XGBoost model, summed over the question's dummies;
- the mean absolute TreeSHAP value, computed on at most 3,000 rows;
- mutual information with the outcome, estimated with 3 nearest neighbours for numeric questions and with the discrete estimator for categorical ones.

With $r_q^{(s)}$ the rank of question $q$ under ranker $s$ (1 = most important; ties get their average rank), the consensus rank is

$$\bar r_q = \frac{1}{3} \sum_{s \in \{\text{gain}, \text{SHAP}, \text{MI}\}} r_q^{(s)} .$$

## 3. Subsampling stability

The consensus ranking is recomputed on $B = 20$ stratified half-samples of the selection data. For each candidate size $k$, the indicator matrix $Z^{(k)} \in \{0,1\}^{B \times d}$ records the top-$k$ questions of every half-sample. Stability is the Nogueira index

$$\hat\Phi(k) = 1 - \frac{\frac{1}{d}\sum_{q=1}^{d} s_q^2}{\frac{\bar k}{d}\left(1 - \frac{\bar k}{d}\right)}, \qquad s_q^2 = \frac{B}{B-1}\,\hat p_q (1 - \hat p_q),$$

where $\hat p_q$ is the selection frequency of question $q$ and $\bar k$ the mean subset size.

## 4. Subset size

The candidate sizes form an integer grid. Each fraction 0.1, 0.2, …, 0.9 is multiplied by $d$ and rounded half to even. The result is clipped to $[2, d-1]$ and duplicates are removed:

| Survey | d | Grid K |
|---|---|---|
| BDHS 2017-18 | 30 | 3, 6, 9, 12, 15, 18, 21, 24, 27 |
| MICS 2022 | 19 | 2, 4, 6, 8, 10, 11, 13, 15, 17 |
| SSGI 2024 | 24 | 2, 5, 7, 10, 12, 14, 17, 19, 22 |

$\overline{AP}(k)$ is the mean average precision over $F = 3$ inner folds. These are stratified group folds for DHS and SSGI and stratified folds for MICS. In each inner training fold the classifier is fitted with the top-$k$ questions of the fold's consensus ranking. The objective is

$$J(k) = (1-\lambda)\,\frac{\overline{AP}(k)}{\max_{k'} \overline{AP}(k')} + \lambda\,\hat\Phi(k), \qquad \lambda = 0.3 .$$

With $k_b = \arg\max_k J(k)$, the one-standard-error rule keeps the smallest $k$ with

$$J(k) \ge J(k_b) - (1-\lambda)\,\frac{\mathrm{sd}_f\{AP_f(k_b)\}}{\sqrt{F}\,\max_{k'} \overline{AP}(k')} .$$

## 5. Final subset

The final subset holds the $k^\*$ questions with the highest selection frequency in $Z^{(k^\*)}$. Ties are broken by mean consensus rank and then by column order.

Sensitivity check (a) changes how $\overline{AP}(k)$ is computed. Inside every inner training fold, the subset of size $k$ is formed with the same frequency rule, from 10 half-samples of that fold.

## 6. Classifier and operating point

The classifier is XGBoost with 300 trees, learning rate 0.05, maximum depth 4, row and column subsampling 0.8 and the histogram method. The threshold $t$ is chosen on out-of-fold (OOF) predictions of the outer training set, using 3 folds:

$$t^\* = \arg\max_{t \in \{0.01, \dots, 0.99\}} F_2(t) \quad \text{subject to} \quad \mathrm{Spec}_{\mathrm{OOF}}(t) \ge 0.60 .$$

If no threshold meets the floor, the threshold with the best $F_2$ is used and flagged.

- **Main analysis:** every OOF prediction uses the subset selected on the whole outer training set.
- **Nested-OOF variant:** the subset is re-selected inside every OOF training part.

## 7. Evaluation protocol

For each of the 5 × 3 outer folds:

1. Every strategy selects questions on the outer training data. For SSGI, all strategies share one stratified subsample of 30,000 records.
2. The threshold is set from OOF predictions. For SSGI, all strategies share one subsample of 60,000 records.
3. The classifier is refitted on the full outer training data.
4. The classifier is evaluated once on the outer test fold.

Reported metrics:

- AP, computed with the step-wise estimator (`average_precision_score`), not as a trapezoidal area;
- ROC-AUC and Brier score;
- recall, precision, specificity, alert rate, F2 and MCC at $t^\*$.

## 8. Statistical comparison

For SA-AGFS minus a comparator, $\delta_j$ is the paired AP difference in outer fold $j$, with $J = 15$ folds. The corrected resampled (Nadeau–Bengio) interval is

$$\bar\delta \pm t_{J-1,\,0.95}\,\sqrt{\left(\frac{1}{J} + \frac{n_{te}}{n_{tr}}\right)\hat\sigma^2_\delta} .$$

SA-AGFS is called non-inferior when the lower bound of the 90% interval exceeds −0.01 AP. The corrected t-test p-values are Holm-adjusted within each survey. The Friedman test, the average ranks and the Nemenyi critical difference are descriptive only, because the outer folds overlap.

## 9. Compared strategies

| Strategy | Criterion | Subset size |
|---|---|---|
| NONE | all candidate questions | d |
| MI | mutual information | inner-CV AP over K |
| CHI2 | Cramér's V; five quantile bins, missing as a level, no continuity correction | inner-CV AP over K |
| mRMR | mutual-information difference, greedy; at most 20,000 records | inner-CV AP over K |
| RFE-XGB | recursive elimination by summed gain, 10% per step | inner-CV AP over K |
| L1-LR | L1 logistic regression; 12 C values from 0.001 to 10; internal 3-fold AP | non-zero coefficients |
| RF-PI | random-forest permutation importance; AP loss on a held-out 25% | inner-CV AP over K |
| XGB-Fixed | summed gain ≥ mean gain | rule |
| XGB-Adaptive | summed gain | inner-CV AP over K |
| Boruta | one shadow per question, 20 iterations, binomial test at 0.05/d | test |
| SHAP-TopK | mean \|TreeSHAP\| | inner-CV AP over K |
| CPSS-Group | complementary pairs stability selection: 20 pairs, top-q gain with q = round(d/2), threshold 0.75 | frequency threshold |
| Consensus-TopK | consensus rank of Section 2, without stability term or frequency aggregation | inner-CV AP over K |
| SA-AGFS | Sections 2-5 | J(k) with the one-SE rule |

The ablation variants are:

- λ = 0 (no stability term);
- a single ranker (gain);
- no one-SE rule;
- dummy-level units;
- dummy-level units truncated at the same number of questions as SA-AGFS (matched group budget).

Supplementary Table S2 of the paper lists every setting.
