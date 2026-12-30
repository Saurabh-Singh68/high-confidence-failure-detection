# When Stable Predictions Are Wrong

Research project for the IIT (BHU) Coforge Data & AI Lab Open Day.

## Start here

1. Open index.html for an offline research demonstration with links to the abstract, interactive evaluation reports, and manuscript.
2. Read documents/Final_Research_Audit.md for verified findings, limitations and primary-source references.
3. Run the statistical replay if you want to reproduce the reported comparisons. No GPU or dataset download is required for this replay.

## Reproduce the main results

Tested with Python 3.13.3 on Windows. Extract the ZIP into a new directory, open a terminal in the extracted directory, then run:

    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r work/phase6/requirements.txt
    .venv\Scripts\python.exe verify_results.py

On Linux/macOS, use .venv/bin/python in place of .venv\Scripts\python.exe.
The script reruns the Phase 6 statistical analysis and Phase 7 supplementary comparison on saved classifier outputs and checks the resulting tables against the originally reported files. Phase 5 detector fitting and statistical replay can be run separately following work/phase5/README.md. The included code is intended for research reproducibility and does not submit anything online.

## Code map

* work/factorial: original Oxford classifier fitting and controlled transformation code, experiment analysis and failure case analysis.
* work/phase3: stability-conditioned review policy analysis.
* work/phase4: foreground and full-image representation bank, feature design and detector analysis.
* work/phase5: detector training, Trust Score, CANARY-Pet, typicality ablations and fitted parameters.
* work/phase6: frozen external experiment, download and duplicate-screening scripts, mask generation, architecture-specific inference and paired bootstrap evaluation. Includes saved external logits, risk scores, flags, split ledger and model parameters.
* work/phase7: adapted FALCON, DCF and ASRS comparisons, exclusion audit, cost benchmark and supplemental analysis.
* results: exported tables and verified results.

## Image-level experiment requirements

The compact replay contains no full image dataset and does not bundle third-party pretrained neural-network weights. The image-level engine requires the original public Oxford-IIIT Pet archives, pinned Tsinghua Dogs mirror, torchvision/PyTorch, pretrained SqueezeNet/ResNet/LRASPP weights and earlier extracted feature caches. Follow the download and reconstruction provenance in work/phase6/README.md and work/factorial/README.md. The included field-level data is sufficient for reproducible statistical replay. Image-level regeneration can differ numerically across environments, and requires additional compute. The archived protocol hashes describe the original run.

## Evidence

The two-architecture H6.1 result is confirmed in the prespecified, mask-eligible fine-grained dog-breed comparison. On ResNet-18 the proportional review policy recovered stable errors with an overall recall loss within the prespecified tolerance. The stable subgroup on SqueezeNet lacked sufficient sample support. Supplemental closest-prior comparisons used previously examined test photos. The FALCON-style learned comparator was close to F4 overall on ResNet-18. See the manuscript and audit for limitations and all citations.

The submission is a research prototype and statistical reproducibility package. No general superiority or first-ever claim is made.
