# Phase 3 reproducibility

Open phase3.html for the standalone report. protocol.md defines the rules. The original research objective is unchanged. This is a retrospective experiment on the existing test set. No image classifier weights or transformation definitions changed.

To re-run the complete evaluation with the recorded M1 scores, use Python with NumPy, SciPy and scikit-learn. From this folder run, in order,

    python lock.py
    python evaluate.py
    python audit.py
    python report.py

The first script only reads validation.csv. It writes locked.json with the validation digest and policy parameters. The validation prediction scores are from the same original detector fit. The existing calibration set had already been used to choose its regularization. Calibration here is logistic recalibration of a scalar risk with a shared slope and group offset. This is a restricted estimate of P(error | M1, group). It cannot change order within either group. No method is guaranteed to be calibrated after shift.

The optional replay.py reconstructs the original M1 fit from saved features because per-image validation scores were not persisted in the previous project. It uses the original detector training data, model specification and regularization. For this step use the prior project with det.npz, val.npz, test.npz, test_jpeg.npz, predictions.csv and selection.json extracted to a sibling folder named factorial. Run replay.py, then lock.py, then replay.py --verify-test. Skip this step for a standalone replay. The maximum difference from saved M1 scores was zero on both test conditions.

- policies.csv gives all 44 review lists in summary. Stable slots are zero-flip slots. chance_ge_observed is an exploratory one-sided hypergeometric tail under uniform selection of the same number of stable photos. It is not corrected for multiple comparisons.
- image_decisions.csv gives one row per eligible photo and band. IDs repeat across bands or conditions. A 1 in a review column means the policy sent that record to review. Labels are used only for evaluation on test.
- rank_metrics.csv contains AUROC and AP for genuine scalar risk scores. B is a quota and has no single probability. Confidence intervals here are for M1 within the stable subgroup. bootstrap.csv gives paired recall differences from A, in fractions. Each replicate resamples eligible photos within the condition and recalculates positions. Intervals exclude calibration fitting variability and are exploratory.
- calibration.csv contains probability diagnostics. thresholds.csv separates validation-locked thresholds from descriptive test ROC points. A log-loss fit for C does not directly optimize review recall.
- same_slots_exploratory.csv compares existing scores within the B stable allocation after inspecting the primary results. audit.json summarizes independent checks of the lists and the leave-one-out validation selection sensitivity. B_balanced gives equal weight to the two group recalls, a secondary trade-off check.
- Existing baseline scores were kept unchanged. M0 includes original confidence, probability and logit margins, entropy and dropout summary statistics. M1 adds operation means of flips, confidence drop, JSD and logit margin change. TTA_drop is the mean signed drop on 30 single views. TTA_MSR39 uses the original and 39 views. MSP is one minus original maximum probability. Trust uses distance ratios in feature space. All methods are evaluated on the same eligible split and review budget. A standalone detector can require fewer model calls than policies B and C. Group membership requires all 39 probes.

## Closest comparisons and scope

- [Jones et al., ICLR 2021](https://arxiv.org/abs/2010.14134) evaluated softmax-response selective classification across groups on five datasets including Waterbirds with ResNet-50. They found that aggregate gains can conceal disadvantages for particular groups. Their accuracy-coverage result for predefined groups does not give a directly comparable fixed-budget error recall for intervention-defined groups.
- [Bahat and Shakhnarovich, 2020, Table 7d](https://arxiv.org/pdf/2006.16705#page=11) report ImageNet validation top-1 AUROC for ResNet18 of 0.8576 for the original maximum response and 0.8692 using augmented response. The classifier, input population, augmentations and metric conditions differ from this conditional pilot. We use the same fixed 39 transformations as the previous pilot for the TTA-MSR control.
- [Guo et al., ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) studied calibration of neural network confidence on image and document benchmarks. Our global and group-adjusted logistic fits operate on the error detector, not the underlying multiclass logits. The fitting objective is binary log loss with a fixed quadratic penalty on the slope departure from one and group offset. We compare against the corresponding global fit.
- [Jaeger et al., ICLR 2023](https://arxiv.org/abs/2211.15259) discuss failure detection protocols and confidence comparisons. Reported results from other classifiers and shifts do not establish a best method here. This phase deliberately limits inputs to prior scores and a no-flip flag. No originality or state-of-the-art claim follows.
