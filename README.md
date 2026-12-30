# When Stable Predictions Are Wrong

### Foreground-aware detection of high-confidence classification failures under distribution shift

![Task](https://img.shields.io/badge/task-error%20detection-364a61)
![Evaluation](https://img.shields.io/badge/evaluation-external%20dataset-16776b)
![Reproducibility](https://img.shields.io/badge/statistical%20replay-verified-16776b)

**A research project investigating a practical problem in reliable machine learning: how can we flag incorrect image classifications even when the model is highly confident and its predicted class survives controlled visual transformations?**

[Research abstract (PDF)](documents/Final_Abstract.pdf) · [Full manuscript](documents/Research_Manuscript.md) · [Final research audit](documents/Final_Research_Audit.md) · [Reproduction guide](REPRODUCE.md)

## Results at a glance

| External evaluation | SqueezeNet 1.1 | ResNet-18 |
|---|---:|---:|
| F4 mean error-detection AUROC | **0.7386** | **0.8091** |
| Gain over strongest prespecified comparator | +0.0355 | +0.0383 |
| Stable error recall at 10% global review | 0% | 0% |
| Stable error recall at 10% proportional review | 21.43% | **51.56%** |
| Mean overall recall loss with proportional review | 0.16 pp | **0.38 pp** |

The external study used 10,291 duplicate-screened Tsinghua Dogs source images from 21 breeds and three controlled corruption families. Metrics refer to mask-eligible predictions with at least 90% classification confidence, averaged equally over Gaussian blur, Gaussian noise, and motion blur. SqueezeNet has insufficient stable-error support for the confirmatory review-policy claim.

![External baseline comparison](figures/external-auroc.png)

## Research contributions

1. **Foreground-aware failure detection (F4).** Fuse prediction confidence, transformation-induced changes and reference-class disagreement measured in both the full-image and foreground embedding spaces of the trained classifier.
2. **Transformation-stable failure analysis.** Characterize incorrect high-confidence predictions whose top label remains unchanged under a 39-probe intervention bank. Retain full probability and distribution statistics, since unchanged labels can conceal substantial uncertainty.
3. **Fixed-budget review evaluation.** Compare global risk ranking with a proportional allocation to stable and unstable predictions. Quantify stable-error recovery and the displacement of other errors under a prespecified two-percentage-point total-recall tolerance.

## Method overview

```mermaid
flowchart TD
    X[Input image] --> C[Frozen classifier]
    X --> T[Controlled transformation bank]
    X --> M[Foreground mask]
    T --> C2[Predictions under 39 probes]
    C --> O[Confidence and uncertainty]
    C --> E[Full-image embedding]
    M --> F[Foreground embedding]
    E --> R[Class-reference support gaps]
    F --> R
    C2 --> S[Stability and probability statistics]
    O --> D[Logistic error detector F4]
    S --> D
    R --> D
    D --> G[Global review ranking]
    D --> P[Proportional review ranking]
    S --> P
```

The original M1 readout has 46 statistics: six original/dropout statistics and four statistics averaged over three strengths for each of ten transformation families. The four are label flip rate, original-class confidence drop, Jensen–Shannon divergence and logit-margin drop. Nine joint brightness/blur probes also enter the zero-flip definition. F4 adds two class-support gaps, computed using the mean of the top five cosine similarities per class in full-image and foreground representations. The risk readout is standardized logistic regression, fitted to development errors only.

## Baselines and verified performance

The prospective external experiment compared six baselines against frozen F4, on matched eligible predictions and review budgets within each architecture.

| Error-ranking method | SqueezeNet overall AUROC | ResNet-18 overall AUROC | ResNet-18 stable AUROC |
|---|---:|---:|---:|
| 1 − maximum softmax probability | 0.6494 | 0.7034 | 0.7746 |
| Mean confidence drop | 0.6788 | 0.7312 | 0.7226 |
| M1 (transformation-based) | 0.7031 | 0.7433 | 0.8033 |
| Trust Score | 0.6459 | 0.7668 | 0.8166 |
| CANARY-Pet | 0.6189 | 0.7022 | 0.7564 |
| M1 + Trust Score | 0.7006 | 0.7708 | 0.8661 |
| **F4 (proposed)** | **0.7386** | **0.8091** | **0.8934** |

Paired source-photo bootstrap intervals (2,000 resamples): F4 versus the strongest planned comparator, SqueezeNet +0.0355 [0.0222, 0.0492] and ResNet-18 +0.0383 [0.0319, 0.0445]. Both pass the prespecified overall-ranking conjunction. CANARY-Pet is a five-neighbor adaptation for the small breed banks.

### Additional closest-method comparisons (retrospective)

| Adapted method | SqueezeNet overall AUROC | ResNet-18 overall AUROC | ResNet-18 stable AUROC |
|---|---:|---:|---:|
| FALCON fixed | 0.5714 | 0.7304 | 0.6672 |
| FALCON learned | 0.6825 | 0.8039 | 0.7815 |
| Decision Consistency Framework | 0.6336 | 0.7086 | 0.7701 |
| ASRS | 0.4442 | 0.5712 | 0.5660 |
| F4 | 0.7386 | 0.8091 | 0.8934 |

On ResNet-18, the paired overall AUROC difference between F4 and learned FALCON is +0.0051 [−0.0061, +0.0163]. Its stable AUROC difference is +0.1119 [0.0571, 0.1742]. These supplemental comparisons were conducted after the external outcomes were inspected and use task-specific adaptations. They are exploratory, with no multiple-comparison adjustment.

Detailed data: [prospective results](results/Phase6_macro.csv), [paired confirmatory decisions](results/Phase6_tests.csv), [supplementary results](results/Phase7_macro.csv), [paired supplementary comparisons](results/Phase7_paired.csv).

## Operational result: same review budget

![Review policy comparison](figures/review-policy.png)

Under global F4 ranking, none of the stable errors reach the reviewer in the primary corrupted cohorts. On ResNet-18, proportional allocation recovered 13, 13 and 7 stable error occurrences under Gaussian blur, Gaussian noise and motion blur respectively, using the same 186, 257 and 163 review slots. These occurrences can include the same source image across shifts. The adjusted lower bound for mean total recall change was −0.89 pp, satisfying the prespecified −2 pp limit.

See [per-condition review results](results/Phase6_tradeoff.csv) and the [complete decision ledger](work/phase6/decisions.csv).

## Seven-phase research process

| Phase | Investigation | Outcome |
|---|---|---|
| 1 | Controlled perturbations and factorial interaction | Transformation evidence adds value; extra interaction benefit uncertain |
| 2 | Stable failures | 40 condition-specific zero-flip errors, 35 unique images in the Oxford pilot |
| 3 | Fixed-budget review | Stable subgroup can be missed by global ranking |
| 4 | Full and foreground reference evidence | Improved overall and stable discrimination in the pilot |
| 5 | Typicality and residual-space ablations | Frozen simpler F4 selected on validation |
| 6 | External architecture and dataset evaluation | Overall ranking confirmed on both architectures |
| 7 | Closest prior methods, cost and exclusion audit | Strongest expanded baseline close overall; group and mask limitations documented |

## Explore the project locally

```bash
git clone https://github.com/Saurabh-Singh68/high-confidence-failure-detection.git
cd high-confidence-failure-detection
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r work/phase6/requirements.txt
.\.venv\Scripts\python.exe verify_results.py
```

Linux/macOS: replace the Python executable with `.venv/bin/python`. Tested on Windows Python 3.13.3. Open `index.html` in a browser for interactive offline reports. The verification script checks file integrity, reproduces eight external result tables and five supplementary result tables, and checks exact equality against the archived files. It starts from saved classifier outputs and needs no GPU or dataset download. The image-level pipeline is included as research source code; it needs the external data, pretrained models and earlier caches described in the [reproduction guide](REPRODUCE.md).

```text
documents/   Abstract, manuscript, final audit, phase reports
figures/     Plots from actual experimental tables
results/     CSV results and paired comparisons
work/        Phase-by-phase Python, saved scores and fitted parameters
index.html  Offline research demonstration
verify_results.py  Statistical replay and integrity check
```

## Limitations

- Evaluation covers fine-grained pet classification. The external dataset contains dogs from 21 mapped breeds while the classifier retains all 37 Oxford outputs.
- Scores are conditional on valid automatic masks. Excluded high-confidence predictions were disproportionately incorrect. Automatic mask accuracy was assessed on Oxford validation, with mean IoU 0.673; external mask accuracy remains unknown.
- Paired statistics condition on fitted classifiers. Reference banks and classifier weights differ by architecture, and detector supervision and inference costs differ across methods.
- The stable subgroup in SqueezeNet lacked the prespecified minimum number of distinct errors. ResNet-18 did not meet the stable-ranking conjunction against every planned baseline.
- Broad combination of confidence, transformation behavior and reference support has strong prior art. The specific foreground-aware detector and review evaluation are the empirical contribution. Publication-level priority remains open.

## Prior work and data

- [Trust Score (Jiang et al., 2018)](https://arxiv.org/abs/1805.11783)
- [Deep k-Nearest Neighbors (Papernot & McDaniel, 2018)](https://arxiv.org/abs/1803.04765)
- [Noise or Signal: The Role of Image Backgrounds in Object Recognition (Xiao et al., 2020)](https://arxiv.org/abs/2006.09994)
- [Augmentation-Sensitivity Risk Scoring (Shu et al., 2025)](https://arxiv.org/abs/2510.01683)
- [FALCON-Discover (Cenacchi et al., 2026)](https://arxiv.org/abs/2607.18278)
- [CANARY (Shin & Kim, 2026)](https://arxiv.org/abs/2610.33063)
- [Decision Consistency Framework (Kalita & Singh, 2026)](https://arxiv.org/abs/2610.36640)
- [Selective Classification Can Magnify Disparities Across Groups (Jones et al., 2021)](https://arxiv.org/abs/2010.14134)
- [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) · [Tsinghua Dogs](https://cg.cs.tsinghua.edu.cn/ThuDogs/)

Research code and experimental artifacts by Saurabh Singh. Dataset and pretrained-weight rights remain with their respective providers. This repository accompanies a research abstract submission and is a research prototype.
