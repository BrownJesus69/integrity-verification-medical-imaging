# Paper plan

**Drafting is on hold until the project lead gives the go-ahead (D-007).** This file only maps intended claims to the experiments that must support them, so that experiments are designed to answer the paper's questions. No prose, no LaTeX.

| Intended claim (conditional on results) | Evidence required | Experiment |
|---|---|---|
| Trust-state separation avoids false authenticity claims when provenance is missing | false-authenticity rate, binary detector vs proposed | E2 |
| The decision policy distinguishes all provenance states correctly | per-state confusion matrix | E1 |
| 2.5D context improves localization of volumetric manipulations at matched cost | Dice / lesion sensitivity with paired CIs | E3 |
| Modality-aware branches generalize better than a shared pipeline | per-modality Dice/AUROC | E4 |
| Calibration improves selective decisions | ECE, AURC | E5 |
| Cryptographic guarantees are preserved when provenance is valid | 0 false accepts on post-sign edits; exact slice localization | E6 |
| Practical overhead is small | verify/hash latency, manifest bytes | E9 |
| Behaviour under generative forgeries | CT-GAN, MedForge results (reported whatever the outcome) | E8 |

Target venue: **undecided, awaiting the project lead's choice** (security / medical imaging / applied AI).
