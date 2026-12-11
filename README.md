# UNODER model code and statistical data

This repository contains the UNODER model implementation and anonymized numerical statistical records. No patient images, dose maps, masks, manuscript text, trained weights, source identifiers, acquisition dates, UIDs, original file paths or private code maps are included.

`case_code` values are randomly assigned within each cohort, independent of original identifiers. Codes are consistent across files in a cohort to preserve paired analyses; identical codes across simulated/clinical folders do not imply the same person. `scan_code` is a within-case arbitrary index, not a date. `sample_code` identifies repeated latent-energy observations, not a patient.

Measurements, dose values, voxel counts, scores and statistical results are copied without rounding or changing results. The numbering does not represent original identifier order. The private mapping is not published.

- [code/](code/): model architecture, portable training/inference, physical-grid gamma calculation and count-based summary scripts.
- simulated/: per-case, per-scan and per-slice PSNR/SSIM; gamma passing/eligible counts; signed PTV-union DVH differences.
- clinical/: 507 scans across24 patients (four image conditions), patient-level registration medians, therapist ratings, Dice counts and gamma counts.
- summaries/: means, sample variances/SD, exact paired p values and Holm-adjusted p values.
- latent_energy/: repeated numerical energy observations.

Image quality is aggregated slice→scan→patient. Registration group statistics use within-patient scan medians; patients are the independent statistical units. Dice=2×intersection/(reference+evaluation), gamma=100×passed/eligible. Zero eligible voxels mean undefined gamma, not zero. Scores are ordinal and retain the original median/range summaries. DVH differences are evaluated minus reference in percentage points, with dose normalized by the reference PTV-union D95 convention. Units follow column labels. Summary statistics can be recomputed from released counts; rerunning spatial gamma or registration additionally requires the source dose grids or images.
