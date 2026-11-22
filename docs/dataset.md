# Dataset design

- Registry of sources, licenses and verification status: `../DATASET_REGISTRY.md`
- How to obtain each source: `data_acquisition.md`

## Storage layout (`E:/MedicalTamperData`, configured in `configs/storage.toml`)
```
raw/          original downloads, never modified (lidc-idri, msd, medforge90k, ct-gan, brats2021)
derived/      metadata tables, canonical arrays, tampered variants, masks, patches (versioned subfolders)
experiments/  per-run outputs: predictions, metrics, logs
checkpoints/  model weights
logs/         acquisition ledgers and long-running job logs
cache/        staging and temporary files, safe to delete
```

## Pipeline stages
acquisition → license verification → DICOM/NIfTI validation → metadata extraction → geometry normalization → **patient-level split** → controlled tampering → masks → manifests → signatures → trust-state simulation → patch extraction → training → evaluation → packaging.

## Per-manipulation record (recipe JSON, one per variant)
`variant_id, family, parameters, seed, source_dataset, source_patient, source_series/volume, split, mask_path or bbox, affected_slices, affects {pixel, metadata, structure}, authorized (bool), expected_detection {integrity, forensic, both}, generator_version (git commit)`.

## Pilot scale
30 CT patients (LIDC) + 30 MRI subjects (MSD), sampled within the fixed split. 3–5 families per modality, 3 seeds, inpainting held out. We expand only once the end-to-end pipeline is validated.
