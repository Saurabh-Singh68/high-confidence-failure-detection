# High-Confidence Incorrect Prediction Detection Under Distribution Shift

Phase 5 · Conditional Information and Evidence Complementarity · Oxford-IIIT Pet pilot

Open Phase5.html directly, even offline. This is a replay of the detector study from saved arrays. The raw photos, segmentation maps, SqueezeNet encoder and earlier project are outside the archive. No new classifier training or new test collection was performed. Treat the identifiers and cached representations as research data.

## Replay on Windows

Extract the whole archive into a new folder. Use Python 3.13, tested on 3.13.3 x64. From that folder, run the following commands in PowerShell. Use the supplied data unchanged. A refit replaces the derived files in that folder.

```
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe model.py fit
.\.venv\Scripts\python.exe model.py test
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe audit.py
.\.venv\Scripts\python.exe report.py
```

To score with the archived coefficients skip the fit step. The test step checks freeze.json against frozen.npz. Small floating-point differences across platforms are possible. Keep Python assertions enabled. The optional extract.py requires the existing sibling factorial and phase4 directories and is only for rebuilding the six inputs from those earlier caches.

## Study map

* protocol.md records the pre-scoring rules. freeze.json and frozen.npz record the selection and parameters. The SHA-256 checks local file integrity only. No external timestamp or preregistration is claimed.
* bank.npz holds training references. det.npz, val.npz, allval.npz, test.npz and test_jpeg.npz store the detector fit, eligible validation, all validation and two eligible evaluation sets. Test IDs may recur across conditions. x is standardized before the linear head, raw is pooled before scaling, z is logits, f4 is the saved 48-column design, group is the original no-flip flag, label is the breed index. Prior scores are for regression checks only.
* grid.csv and crossfit.csv contain tuning records. scores.csv has risk scores, with larger values indicating higher estimated risk. decisions.csv holds a 0/1 flag per method and policy. cases.csv includes ranks for all zero-flip errors. birman.csv documents distances for the three original clean examples.
* ranking.csv contains AUROC and average precision (AP) for all eligible photos and for the stable subgroup. review.csv records slots, hits, precision and recall. paired_ranking.csv and paired_review.csv report A minus B in native units. Multiply recall differences by 100 for percentage points. Intervals use 2,000 paired resamples within each condition. For ranking, resample each outcome separately. For operational metrics, rerank whole resampled cohorts and recompute quotas. Omit undefined stable recall when a resample has no stable errors. A zero-width percentile interval can reflect no empirical hits. It does not guarantee zero population recall.
* audit.json records computed checks. These check the analysis from cached features, without testing raw-image preprocessing or manually rechecking masks. manifest.sha256 covers the original archive contents except itself. replay.json describes a clean-directory replay.

## Fixed candidate and confirmation plan

F4 combines 46 M1 features with full-image and foreground support differences. Use the archived standardized logistic readout, C=0.1. Maintain the global and proportional 10% policies separately. No additional feature selection on these images. The full comparison is exploratory. A stronger AUROC does not establish a higher number of errors caught at the review cutoff.

For confirmation, register the independent architecture, untouched photo IDs, separate clean fitting and calibration pools, corruption families and severities, sample-size target and operational success criterion before inspecting any new outcome. Use the same 37-label task where feasible. Evaluate a different classifier architecture with its own independently fitted reference bank, preprocessing and logistic parameters under the locked F4 recipe. This tests recipe transfer. Also test the archived detector as-is on compatible untouched inputs to measure fixed-model transfer. Keep any auxiliary independent encoder as a separate future hypothesis. Use unseen corruptions such as sensor noise and defocus with an identity-preservation check. No such results are reported here.

Keep ≥90% primary and ≥99% secondary. Retain B1, B2, B3, B4, MSP and mean drop. Report mask availability and inference cost. If reference masks are unavailable, define an automatic-mask evaluation separately. At identical review counts compare overall and stable recall, AP and AUROC. Decide in advance how much overall recall loss is acceptable for stable recall. Resample by source photo across repeated corruptions and account for planned multiple comparisons. Preserve all negative results and report the number of stable errors per condition.

## Literature and scope

* [Shin & Kim, 19 October 2026, CANARY, §5 and Appendix F](https://arxiv.org/pdf/2610.33063#page=8). Preprint on failure prediction under shift. Table 8 reports ViT-B/16 AUROC for MSP and CANARY of 0.6842 and 0.6865 on ImageNet-A, 0.8272 and 0.8289 on ImageNet-R, 0.8575 and 0.8577 for ImageNet-C noise. These are different tasks and cohorts from our confidence-filtered Pet experiment. The paper's 100th in-class neighbour is undefined here. B3 implements the paper formula with fixed k=5. See protocol.md for every cross-fit choice and the same-validation control. No author-code replication or direct benchmark victory is claimed.
* [Jiang et al., NeurIPS 2018, Trust Score](https://arxiv.org/abs/1805.11783). Prediction reliability by nearest-class agreement, including precision by percentile on CIFAR-10 with VGG-16. B2 uses raw pooled features, classwise 90th-percentile filtering by tenth-neighbour radius, and negative log trust. B4 adds that score to M1.
* [Bahat & Shakhnarovich, 2020](https://arxiv.org/abs/2006.16705) study test-time augmentation for confidence estimation. Mean confidence drop is a simple local comparator. M1 is the existing project method. Neither is labelled a replication of that paper.
* [Jones et al., 2021](https://arxiv.org/abs/2010.14134) examine subgroup disparities under selective classification. Their groups and risk-coverage setting differ from the no-flip quota here.

No exhaustive novelty or state-of-the-art claim. Calibration data, supervision, mask requirements and test-time computation differ across methods even where photo IDs and review budgets match.
