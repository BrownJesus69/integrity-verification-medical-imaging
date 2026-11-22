# Evaluation protocol

Fixed before any model is trained (2026-11-22). Changes require a `DECISIONS.md` entry.

## Units and splits
- **Primary unit:** patient or source subject. Slice and pixel metrics are secondary and always reported alongside patient-level results.
- **Split:** 70/15/15 by patient, seed from `configs/` (default 20261122), created before any tampering. Every derived artifact inherits its source patient's split.
- **External sets** (CT-GAN, MedForge) are evaluation-only. CT-GAN source patients are forced into the LIDC test split or excluded (R-003).
- **Held-out family:** inpainting is never seen in training.

## Metrics
| Level | Metrics |
|---|---|
| Patient / volume | AUROC, AUPRC (score = max or top-k mean of the localization map) |
| Slice | AUROC |
| Pixel | Dice, IoU (on tampered volumes; empty-mask handling reported separately), 95th-percentile Hausdorff distance where masks are compact |
| Lesion / region | sensitivity at a fixed FP/scan, false-positive regions per scan (connected components after thresholding) |
| Calibration | ECE (15 bins, equal mass), reliability diagrams, Brier score |
| Selective prediction | risk–coverage curve, AURC, risk at 80/90% coverage |
| Trust states | per-state precision/recall, full confusion matrix, false-authenticity rate |
| Systems | peak VRAM, train time, inference latency (GPU and CPU, batch 1, warm), verification time per series, manifest generation time and size |

## Statistics
- 95% CIs by patient-level bootstrap (2,000 resamples).
- Paired comparisons (2D vs 2.5D, shared vs branch) use paired bootstrap on per-patient differences. Repeated-run variance is reported over ≥3 training seeds.
- Thresholds, temperatures and abstention bands are chosen on validation only.

## Reporting rules
- Every number in a table is produced by a script from logged per-sample predictions. No hand-entered results.
- Forensic outputs are always described as "suspicion" or "localization of likely manipulation", never as proof.
