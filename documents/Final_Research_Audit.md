# Final submission audit

Research problem: High-Confidence Incorrect Prediction Detection Under Distribution Shift

Prepared for the Coforge Data & AI Lab research abstract and poster competition, IIT (BHU), Varanasi. The supplied Open Day poster states 30 December abstract deadline, 2 January results, 5 January poster deadline, and 9 January 2027 presentation. It provides no abstract word limit. The official lab page is https://www.iitbhu.ac.in/cf/ailab.

## Evidence and audit status

| Phase | Finding | Final audit |
|---|---|---|
| 1 — Controlled transformations | M1 improves over M0 in the pilot. Under JPEG at ≥90% the AUROC difference is +0.12625 [0.09540, 0.15948]. Strength and interaction features did not establish further improvement. | Re-executed factorial/audit.py, 138 AUROC checks passed. |
| 2 — Recurrence and persistent errors | Clean ≥90% has 25 zero-flip cases among 322 errors; JPEG ≥90% has 15 among 309. The two conditions contain 40 occurrences, 35 unique photos. Three clean errors remained ≥90% throughout all 39 probes. | Recomputed threshold, prediction and stability counts directly from all 37-class cached logits. All four reported counts matched. |
| 3 — Review allocation | The same-budget between-subgroup allocation is a distinct operational choice. | Re-executed phase3/audit.py, all 44 lists matched including image identifiers. |
| 4 — Representation evidence | M1 plus full-image and foreground support (F4) improves JPEG ≥90% overall AUROC from 0.7590 to 0.8376, stable AUROC from 0.6282 to 0.8047. | Re-executed phase4/audit.py, 3,712 query-view checks, 56 AUROC/AP pairs and 36 lists passed. |
| 5 — Typicality and freeze | P3 adds two typicality measures. P3 minus F4 AUROC +0.00454 [−0.00211, +0.01107]. Clean validation tie selects smaller F4. | Re-executed phase5/audit.py, 1,856 distance pairs, 88 ranking pairs and 88 lists passed. |
| 6 — External validation | H6.1 passes both architectures. H6.2 does not satisfy the two-architecture conjunction. H6.3 passes ResNet-18; SqueezeNet has inadequate prespecified stable-error support. | Re-executed phase6/audit.py, 224 AUROC/AP pairs, 224 review lists, 120 expanded bootstrap checks passed. Fixed directory and model hash checks passed. |
| 7 — Closest methods and cost | FALCON-learned adaptation on ResNet-18 performs near F4 overall, whereas the stable subgroup difference favors F4 in a retrospective comparison. Excluded masks disproportionately remove errors. | Prior five-output replay matched byte-for-byte. Final cross-phase audit recomputed all reported overall and stable macro AUROC values and F4 review deltas against matched source IDs. |

The cross-phase script independently verified CRC integrity of all seven experiment archives and recalculated Phase 2 counts, external means, FALCON-style results, and quota outcomes. These checks use preserved classifier and probe outputs and fitted parameters. They do not constitute a fresh end-to-end retraining or independent replication by another laboratory.

## External results used in the abstract

Primary population: original confidence ≥90%, automatic mask area strictly between 2% and 98%, equal-weight average over Gaussian blur, Gaussian noise and horizontal motion blur. The 10,291 external source photos (10,427 candidates less 55 Oxford matches and 81 within-source matches) are not the number of eligible predictions. Eligible source-condition occurrences are 1,188/1,372/941 for SqueezeNet and 1,857/2,567/1,622 for ResNet-18. Sources can recur across conditions. The corrupted conditions have 43 and 56 distinct stable-error sources respectively.

| Metric | SqueezeNet 1.1 | ResNet-18 |
|---|---:|---:|
| Strongest of six planned baselines, overall AUROC | 0.7031425 (M1) | 0.7707643 (M1+Trust) |
| F4 mean overall AUROC | 0.7386059 | 0.8090609 |
| Paired advantage with 95% percentile interval | +0.03546 [0.02223, 0.04922] | +0.03830 [0.03191, 0.04451] |
| Adjusted one-sided lower bound | +0.02108 | +0.03150 |
| Global F4 stable recall | 0% | 0% |
| Proportional F4 stable recall | 21.43% | 51.56% |
| Mean overall recall change | −0.16 pp | −0.38 pp |
| Adjusted lower bound for overall recall change | −0.34 pp | −0.89 pp |
| FALCON-style learned mean AUROC | 0.68254 | 0.80393 |
| F4 stable AUROC | 0.74217 | 0.89342 |
| FALCON-style learned stable AUROC | 0.58599 | 0.78155 |

Phase 6 bootstraps used 2,000 source-photo resamples shared across conditions. The decision bound is the 1.667th percentile with α=0.05/3 allocated across the three conjunction hypotheses. On ResNet-18 the adjusted lower bound for stable recall gain was +39.05 pp and overall recall change −0.89 pp, above the −2 pp tolerance. Counts of 33 gained stable errors and 43 displaced other errors are condition-specific, and need not represent distinct photos.

## Claim boundaries

* The contribution is the specific whole-image and foreground class-reference disagreement fusion with transformation features, plus the study of zero-flip errors under a fixed review budget. Reference consistency, perturbations, calibration and subgroup allocation have precedents. Exact priority remains unestablished.
* Six planned comparators were included in the confirmatory experiment. The closest-prior additions were retrospective. The ResNet-18 F4 versus FALCON-style overall difference is +0.00513 [−0.00614, +0.01634]. Stable difference +0.11187 [0.05715, 0.17418] is exploratory and unadjusted. The adaptation differs from original binary tabular FALCON.
* Phase 6 uses a 37-output fine-grained classifier trained on Oxford; the external cohort contains 21 dog breeds. Only the SqueezeNet coefficients are transferred unchanged. ResNet-18 independently fits the frozen method recipe using Oxford development splits.
* Automatic segmentation is required. All eight architecture-condition combinations had higher error rates among excluded high-confidence images. For ResNet-18 Gaussian blur, excluded error rate is 70.0% versus 40.4% included. Therefore report mask-eligible detection rather than results for all incoming images.
* Stable refers to identical top-1 labels under the 39 tested interventions. It can coexist with changing probabilities. The experiments do not establish invariant correctness or universal guarantees. Some zoom probes can produce near-identical images.
* No external test outcomes were used to fit the original Phase 6 model. External sources were duplicate-screened against Oxford but possible pretraining exposure and same-animal identity overlap are unresolved.
* No state-of-the-art or first-ever claim. The additional methods have different original objectives, data and resources.

## Closest literature checked

- Jiang et al. (2018), Trust Score — https://arxiv.org/abs/1805.11783
- Papernot & McDaniel (2018), Deep k-Nearest Neighbors — https://arxiv.org/abs/1803.04765
- Xiao et al. (2020), image background dependence — https://arxiv.org/abs/2006.09994
- Bahat & Shakhnarovich (2020), augmented confidence — https://arxiv.org/abs/2006.16705
- Shu et al. (2025), augmentation sensitivity on chest radiographs — https://arxiv.org/abs/2510.01683
- Cenacchi et al. (2026), FALCON-Discover — https://arxiv.org/abs/2607.18278
- Shin & Kim (2026), CANARY — https://arxiv.org/abs/2610.33063
- Kalita & Singh (2026), Decision Consistency Framework — https://arxiv.org/abs/2610.36640
- Jones et al. (2021), subgroup selective classification — https://arxiv.org/abs/2010.14134

Primary archived evidence: Phase6_tests.csv, Phase6_macro.csv, Phase6_coverage.csv, Phase6_tradeoff.csv, Phase7_macro.csv, Phase7_paired.csv, Phase7_mask_exclusions.csv, Phase7_manuscript.md. The local workspace script work/final_audit.py repeats the cross-phase calculations.
