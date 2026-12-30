# High-Confidence Incorrect Prediction Detection Under Distribution Shift

Phase 6 • External evaluation • Automatic mask track

Open Phase6.html in a browser. The tables expand offline. The primary decisions use only the three corrupted ≥90% cohorts. Do not pool clean, ≥99% and ≥90%. Read protocol.md for the local prospective rules and references.md for primary sources. The 2 percentage point total recall margin was chosen by the researcher before evaluation. The remaining numeric design choices are prospective implementation choices. This phase does not assess publication novelty.

## Replay from stored classifier outputs

Use an extracted copy. Windows Python 3.13.3 was used. The statistics do not require a GPU or network once dependencies are installed. From the extracted Phase6 folder in PowerShell, run

```
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe replay.py
```

The replay compares regenerated CSV files in a temporary folder. It starts from saved classifier logits, error detector scores, mask areas, stability flags and the source ledger. It does not regenerate pixels, masks or fits. No photos or external pretrained weights are bundled. The CSV files show full precision. File hashes are provided for integrity, not independent timestamping.

## Reading the results

* A uses archived SqueezeNet 1.1 coefficients. B uses an independently fitted ResNet-18 recipe. Tsinghua was external for both. It is a dog-only subset of a 37-output task. Architecture-specific confidence thresholds select different populations.
* tests.csv is the decision ledger. Read one row per required component, with result pass, fail or insufficient. H6.1 and H6.2 require all six paired F4 differences on both architectures to clear zero. H6.3 requires both stable and overall recall components on both architectures. The chosen margin is −0.02 on the native scale. lower_bound uses a stricter decision rule than the descriptive two-sided interval. A failure to confirm does not prove no effect.
* macro.csv reports equal-weight averages across Gaussian blur, Gaussian noise and horizontal motion blur. g means global and p means proportional. stable denotes zero prediction flips across the 39 probes. Each bootstrap replicate uses one shared resample of the entire retained source ledger. Missing denominators yield undefined metrics. Fewer than 95% finite draws prevents a decision. Repeated photos can appear in multiple shifts and correctness can change.
* coverage.csv records the two eligibility filters. excluded_errors refers to errors above the threshold with unusable masks. The population excludes those predictions for every comparator. ranking.csv and paired.csv report score performance. AUROC uses half credit for ties and AP is non-interpolated average precision. review.csv and tradeoff.csv show decisions in each cohort. Hits include stable hits. tradeoff counts all gained and all lost errors, even if they cancel. All recall rates and deltas are fractions.
* decisions.csv has source IDs, 0-based Oxford true and predicted breed indices, original confidence, error flag, stable flag, risk scores and review flags. Sources can recur across views and nested thresholds. source in sources.csv combines the pinned parquet shard and row. index is a position in retained source order and refers to idx in the analysis. classes.json converts Oxford indices to breed names.
* MSP means 1 minus maximum softmax probability. Drop is mean confidence drop. B1 is M1, B2 is negative log Trust Score, B3 is CANARY-Pet, B4 is M1 plus B2. Larger scores indicate more risk. F4 is the locked two-gap addition to B1. Calibration and resource budgets differ for simple scores, supervised readouts and CANARY-Pet. Global and proportional list sizes match.
* audit.json covers the full workspace run. parity.json compares the old validation outputs to this GPU execution environment. The reference check excludes two seeded dropout columns. Segmentation IoU in runtime.json is measured on Oxford validation only.

## Image-level pipeline provenance

The source snapshot preserves the relative work/phase6, work/phase5, work/phase4 and work/factorial layout. The full local project contains the prior Oxford arrays and externally downloaded files needed for image-level inference. These are deliberately separate from the compact statistical replay. The two archives are unnecessary for opening the standalone report.

1. Inspect work/phase6/lock.json, trained.json and protocol.md before running anything. Preserve originals in separate directories. The original lock is immutable. Do not recreate it and present a new timestamp as the original.
2. download.py retrieves the pinned Tsinghua parquet shards and ResNet weights. LRASPP weights are from https://download.pytorch.org/models/lraspp_mobilenet_v3_large-d234d4ea.pth. The source metadata, official weight hashes and all data choices are recorded. Source metadata from a fresh API response may change. Use the included raw/source.json for hash checks.
3. In the original project cohort.py builds the duplicate-screened external data. engine.py train fits B only on Oxford and freezes the result. engine.py test uses those fits, the archived A fits and locked corruptions. It skips existing output files for resumability, so use a fresh working copy for a genuinely new execution. No classifier or detector is fitted to external test data. Random training and GPU variation can affect a fresh image-level fit. The mask model sees only the current input. The two architectures share each mask. The pretrained auxiliary segmenter contributes no learned representation to the score.
4. stats.py calculates results from arrays. audit.py runs full-workspace checks. parity.py performs the GPU validation replay. report.py formats the verified run, including static explanatory text about this cohort. The report is specific to these inputs.

Image environment included torch 2.14.1+cu130, torchvision 0.29.1+cu130, pillow 13.0.0, pyarrow 27.0.0, requests 2.34.2 and the packages in requirements.txt. No assessment of human-perceived label preservation, individual animal identity or backbone pretraining overlap is claimed.
