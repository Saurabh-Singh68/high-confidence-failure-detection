# When Stable Predictions Are Wrong: Detecting High-Confidence Classification Failures Under Limited Review Budgets

Working manuscript — High-Confidence Incorrect Prediction Detection Under Distribution Shift

## Abstract

Image classifiers can give highly confident incorrect predictions that retain their predicted class under controlled image transformations. We investigate whether foreground-specific reference evidence improves post-hoc error detection and whether a fixed review budget can expose stable errors. Our detector, F4, combines confidence and transformation statistics with relative class support from full-image and foreground embeddings of a frozen classifier. In an exploratory Oxford-IIIT Pet study, representation evidence improved error ranking, while a global ranking missed transformation-stable errors at a 10% review budget. We froze the feature definition and evaluated it on 10,291 duplicate-screened external Tsinghua Dogs images spanning 21 breeds, using SqueezeNet 1.1 and ResNet-18 under three fixed corruptions. Among mask-eligible high-confidence predictions, F4 improved mean error AUROC over the strongest of six planned comparators from 0.7031 to 0.7386 and from 0.7708 to 0.8091, respectively. A retrospective comparison with a multiclass FALCON-style adaptation yielded similar overall AUROC for ResNet-18 (0.8039), with a larger stable-subgroup difference. Proportional allocation of review slots increased mean stable-error recall from zero to 51.56% on ResNet-18, with mean total recall loss of 0.38 percentage points, satisfying a prespecified two-point tolerance. SqueezeNet had insufficient distinct stable errors for the corresponding confirmatory decision. These findings support foreground-aware ranking and identify an operational trade-off within fine-grained pet classification.

## 1. Introduction

High confidence can coexist with misclassification under shift. Selective classification addresses uncertainty by referring a subset of predictions for human review. A detector's AUROC reflects pairwise ranking across a cohort. Operational performance at a fixed review capacity depends on the location of errors in the highest-risk tail. In particular, the same detector may rank incorrect stable predictions above correct stable predictions while prioritizing unstable errors globally.

We examine three specific empirical contributions: a foreground-aware fusion of controlled prediction behaviour and class-reference evidence, characterization of high-confidence errors whose labels persist under 39 probes, and evaluation of stability-conditioned review with an explicit total-recall tolerance. The study uses post-hoc failure detection over trained classifiers.

## 2. Related work and positioning

Trust Score compares classifier predictions with nearby reference classes [1]. Deep k-Nearest Neighbors evaluates label support across learned representations [2]. Prior background-intervention studies show that contextual information can affect object classification [3]. Test-time augmentation has also been used for confidence estimation and anomaly detection [4,5].

The closest overlap concerns structured combinations of certainty, reference support and perturbation behaviour. FALCON-Discover studies such combinations in binary tabular benchmarks and reports capture of false-confidence events under fixed review fractions [6]. DCF examines the additional predictive information of label stability and confidence deviation and supplies a margin-based no-flip analysis [7]. ASRS studies representation sensitivity to rotations and validation-anchored subgroups in chest radiograph models [8]. CANARY introduces predicted-class residual typicality for failure detection [9]. Selective classification has previously been shown to affect subgroup disparities [10].

The literature supports each broad component. Our specific focus is relative support in two spatial views and the resulting review allocation for the observable zero-flip subgroup. The targeted assessment found no exact equivalent among the examined sources. Priority remains uncertain and needs further literature verification before submission.

## 3. Method

Let the frozen classifier output probabilities p(x) over 37 classes. Write h(x) for the top predicted class, c(x) for its probability, and E(x)=1 when h(x) differs from the annotated label. Evaluation is conditional on c(x)≥0.90, with ≥0.99 descriptive.

M1 includes six original-output and dropout statistics: maximum probability, probability margin, logit margin, entropy, and mean and standard deviation of the original predicted class probability under ten dropout draws. For each of ten probe families, average four statistics across three strengths: flip indicator, signed confidence drop of the original class, Jensen–Shannon divergence in bits, and logit-margin drop against the original runner-up. This gives 46 features. The probe families are background blur, brightness, contrast, saturation, neutral background, context replacement, two translations, zoom out and constrained zoom in. Nine joint blur–brightness probes complete the 39-probe set for the stability indicator G(x).

For each view v (full and foreground), let s_v,c(x) be the mean of the five largest cosine similarities between the normalized standardized encoder embedding and reference embeddings for class c. The reference bank contains classifier-training photos with annotated breed labels. F4 adds two scores R_v(x)=max_{c≠h(x)} s_v,c(x)−s_v,h(x)(x). Foreground images retain annotated subject and border pixels and replace background with mid-gray during fitting. External evaluation uses fixed automatically obtained masks. A standardized logistic detector is fitted on eligible development samples. C is selected from {0.01, 0.1, 1} by clean validation AUROC.

Define G(x)=1 when all 39 probe labels equal h(x). For a cohort of n eligible predictions, the review capacity is k=ceil(0.1n). Global review selects the k largest risks. Proportional review assigns round-half-up(k × mean(G)) slots to the stable subgroup and the rest to the unstable subgroup. Each subgroup is ranked by detector risk. Both policies use exactly k reviews.

## 4. Experimental protocol

The five-phase exploratory Oxford study used 2,019 classifier-fit, 1,157 detector-fit, 496 validation and 3,659 eligible-mask official test photos. The original classifier is a frozen ImageNet SqueezeNet 1.1 encoder with a trained 37-class dropout-linear head. The external architecture uses frozen ImageNet ResNet-18 and the same head fitting recipe. The detector was selected using clean validation before external scoring. F4 coefficients are archived for SqueezeNet and fitted on Oxford development data for ResNet-18.

Both partitions of a pinned Tsinghua Dogs mirror [11] were used exclusively for external evaluation. Twenty-one unambiguous breed correspondences were selected. An RGB and perceptual-hash screen including reflections removed 55 Oxford matches and 81 within-source matches, leaving 10,291 of 10,427 candidates. Class frequency is imbalanced. The original 37 outputs are retained. Images are resized to 96×96. Three independent corruption views use Gaussian blur (σ=1.2 px), Gaussian noise (σ=0.04 on [0,1]), and horizontal motion blur (7 px). A pretrained LRASPP MobileNetV3 model supplies cat-or-dog masks. Area must be strictly between 2% and 98%. Oxford validation mask IoU was 0.673.

The external study compared 1−MSP, mean confidence drop, M1, Trust Score, CANARY-Pet, M1+Trust and F4. CANARY-Pet uses five neighbors because the original 100 cannot be obtained from the small breed banks. All comparisons use matched eligible samples and review capacity per architecture and condition. Different test-time computation and calibration requirements remain.

The primary statistics are equally weighted means over the three corrupted ≥90% cohorts. We use 2,000 paired source-photo bootstraps with reranking, recomputing quotas each replicate. For each of three conjunction hypotheses, a one-sided lower bound at α=0.05/3 must exceed zero for every required improvement; H6.3 additionally requires the lower bound on total recall change to exceed −0.02. Each relevant group needs at least 50 distinct correct and 50 distinct incorrect photos across shifts and ten per shift. Both architectures must pass. The protocol was locally timestamped and hashed before external scoring.

## 5. Confirmatory results

{{PHASE6_TABLE}}

Against M1, F4 improved overall AUROC by 0.0355 [0.0222, 0.0492] for SqueezeNet and 0.0658 [0.0579, 0.0740] for ResNet-18. Versus the strongest planned ResNet-18 baseline M1+Trust, the improvement was 0.0383 [0.0319, 0.0445]. H6.1 passed all comparisons. H6.2 remained inconclusive on SqueezeNet (43 distinct stable error sources, eight in the noise condition). On ResNet-18, F4 improved stable AUROC over five baselines but the difference against M1+Trust was uncertain, 0.0273 [−0.0058, 0.0629]. H6.2 did not pass the conjunction.

Under global F4 review, neither architecture caught a stable error in the three primary conditions. Proportional F4 on SqueezeNet gained 10 stable error occurrences and lost 14 other errors across conditions. On ResNet-18 it gained 33 and lost 43. Mean stable recall increased by 21.43 and 51.56 percentage points while mean overall recall changed by −0.16 and −0.38 points, respectively. The adjusted lower bounds on ResNet-18 stable recall gain and total recall change were +39.05 and −0.89 points. H6.3 passed on ResNet-18, while SqueezeNet lacked the prespecified subgroup support. The counts are condition-specific occurrences and may include the same source photo more than once.

## 6. Supplementary closest-prior comparisons

{{PRIOR_TABLE}}

FALCON-learned is the closest numerical comparator. For ResNet-18 its overall mean AUROC is 0.8039, versus 0.8091 for F4, a difference of 0.0051 [−0.0061, 0.0163]. The stable subgroup difference is 0.1119 [0.0571, 0.1742]. On SqueezeNet, the overall difference is 0.0561 [0.0367, 0.0757]. These retrospective intervals are descriptive and have no multiplicity adjustment. F4's overall superiority over the expanded comparison panel remains uncertain. The stability-specific result motivates a future independent comparison. The ASRS score was designed for subgroup characterization and its scalar ranking is an additional diagnostic.

The external images were previously examined when these supplementary analyses were planned. We therefore treat the comparisons as retrospective evidence. Fixed classifiers and F4 parameters are preserved. FALCON-style uses the frozen classifier's standardized pooled vectors and training reference bank (ten neighbors, three mixing strengths). Its multiclass adaptation uses top-two probability margin, multiclass entropy, dominant neighbor-label fraction, prediction agreement, and original-class probability drift. The fixed equation and error-weighted logistic adaptation use the published structure, with η=1 and the shared clean validation C grid. It has no separately cross-fitted classifier library or calibration-clustering stage. DCF uses the published six operator types and settings at 96×96 and alpha 0.5, comparing maxima even when labels change. ASRS uses summed Euclidean raw pooled displacement for four rotations (±15°, ±30°), with gray padding and Oxford eligible clean validation quartiles. The classifiers' existing encoders replace RAD-DINO. This is an adapted sensitivity score rather than the original clinical cohort analysis. No additional encoder is used.

## 7. Mask exclusions and computational cost

{{MASK_TABLE}}

In every architecture-view combination at the primary threshold, excluded predictions had a higher error rate. ResNet-18 under Gaussian blur, for example, excluded 504 high-confidence predictions, of which 353 were incorrect (70.0%), compared with 40.4% errors in the included group. This selection effect restricts the reported detector performance to mask-eligible predictions. Error rates for excluded predictions were computed from original classifier logits and labels without estimating detector scores.

{{COST_TABLE}}

Median batch-one end-to-end latency was 28.18 ms for SqueezeNet and 34.07 ms for ResNet-18, compared with 2.33 and 3.32 ms for original encoding and classifier output. At batch size 32 the corresponding total cost per image was about 7.99 and 11.19 ms. These measurements characterize the full feature extraction and combined baseline scoring implementation, including additional readouts, so they are an upper-path measurement rather than an isolated optimized F4 deployment. GPU peak allocated memory includes resident network tensors and transient tensors, and excludes CUDA allocator reservations.

The accuracy and operational results apply to the mask-eligible population. Runtime measurement uses the local RTX 3050 GPU, includes original encoding, automatic segmentation, the frozen probe extraction and combined readout costs, and excludes model loading and disk decoding. Batch measurements use five warm runs per architecture and size. The annotation and automatic-mask tracks have different availability and accuracy characteristics.

## 8. Discussion and limitations

The overall AUROC improvement transfers across the evaluated architectures and external corruptions in this domain. A stable label is an observable prediction property and can coexist with wrong classification. The quota can recover stable errors that the global ranking misses, with an explicitly measured loss of other detections. Such a policy reflects priorities that must be defined with the intended reviewer.

The dataset is limited to fine-grained pet breeds, the test domain only includes dogs, masks can exclude a disproportionately difficult subset, and pretrained-model exposure or same-animal overlap cannot be ruled out by perceptual screening. The classifier-training references can be unusually well fitted. The number of stable incorrect sources is limited. The comparison against original published benchmarks is indirect because the task, class count, mask inputs, perturbations, and resource cost differ. Intervals quantify sampling uncertainty conditional on fitted classifiers and detector parameters. Independent model fitting variability remains unmeasured. Stable-error subgroup benefits and the cost trade-off need wider confirmation. This work gives no guarantee of identifying every confident error.

## 9. Conclusion

A frozen classifier's behavior under controlled transformations and its spatially separated reference support jointly improve ranking of high-confidence classification failures in the planned external evaluation. Proportional review recovered otherwise unreviewed stable errors on ResNet-18 within the predefined overall recall tolerance. Performance in the sparse SqueezeNet subgroup remains uncertain.

## References

1. Jiang et al. (2018), To Trust Or Not To Trust A Classifier. https://arxiv.org/abs/1805.11783
2. Papernot and McDaniel (2018), Deep k-Nearest Neighbors. https://arxiv.org/abs/1803.04765
3. Xiao et al. (2020), Noise or Signal. https://arxiv.org/abs/2006.09994
4. Bahat and Shakhnarovich (2020), Classification Confidence Estimation with Test-Time Data-Augmentation. https://arxiv.org/abs/2006.16705
5. He et al. (2022), Anomaly Detection with Test Time Augmentation and Consistency Evaluation. https://arxiv.org/abs/2206.02345
6. Cenacchi et al. (2026), FALCON-Discover. https://arxiv.org/abs/2607.18278
7. Kalita and Singh (2026), When Does Perturbation Consistency Add Information Beyond Softmax Confidence? https://arxiv.org/abs/2610.36640
8. Shu et al. (2025), Uncovering Overconfident Failures in CXR Models via Augmentation-Sensitivity Risk Scoring. https://arxiv.org/abs/2510.01683
9. Shin and Kim (2026), A Canary in the Neural Mine. https://arxiv.org/abs/2610.33063
10. Jones et al. (2021), Selective Classification Can Magnify Disparities Across Groups. https://arxiv.org/abs/2010.14134
11. Zou et al. (2020), A new dataset of dog breed images and a benchmark for fine-grained classification. https://cg.cs.tsinghua.edu.cn/ThuDogs/
12. Parkhi et al. (2012), Cats and Dogs. https://www.robots.ox.ac.uk/~vgg/data/pets/

## Reproducibility

The Phase 6 statistical replay archive contains cached outputs, cohort ledger and bootstrap code. Phase 7 source and score files contain supplementary analysis. Full image-level inference depends on the downloaded datasets and model weights in the local research workspace.
