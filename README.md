# UNODER statistical data

This repository contains numerical statistical records only. No patient images, dose maps, masks, manuscript text, software, source identifiers, acquisition dates, UIDs, original file paths or private code maps are included.

`case_code` values are randomly assigned within each cohort, independent of original identifiers. Codes are consistent across files in a cohort to preserve paired analyses; identical codes across simulated/clinical folders do not imply the same person. `scan_code` is a within-case arbitrary index, not a date. `sample_code` identifies repeated latent-energy observations, not a patient.

Measurements, dose values, voxel counts, scores and statistical results are copied without rounding or changing results. The numbering does not represent original identifier order. The private mapping is not published.

- simulated/: per-case, per-scan and per-slice PSNR/SSIM; gamma passing/eligible counts; signed PTV-union DVH differences.
- clinical/: 507 scans across24 patients (four image conditions), patient-level registration medians, therapist ratings, Dice counts and gamma counts.
- summaries/: means, sample variances/SD, exact paired p values and Holm-adjusted p values.
- latent_energy/: repeated numerical energy observations.

Image quality is aggregated slice→scan→patient. Registration group statistics use within-patient scan medians; patients are the independent statistical units. Dice=2×intersection/(reference+evaluation), gamma=100×passed/eligible. Zero eligible voxels mean undefined gamma, not zero. Scores are ordinal and retain the original median/range summaries. DVH differences are evaluated minus reference in percentage points, with dose normalized by the reference PTV-union D95 convention. Units follow column labels. This release does not rerun3D gamma searches or image registration.

## Reading the fields

- In clinical ratings, sampling_code0 means original FullCBCT;16/32/64 denote enhanced sparse conditions. Criteria1/2/3 mean bony landmark clarity, peritarget bone boundaries and overall IGRT usability. Readers1/2 correspond to the two therapists.
- Primary manuscript Dice uses reference=pct_saved_sharedFull (10 cases×4 conditions). Other reference comparisons are retained as additional numerical records and should not be pooled into the primary summary.
- Clinical gamma uses doses recalculated on Full2CT outputs as reference; this is not an independent dose ground truth. Simulated gamma records retain all available criteria and individual target regions; manuscript gamma uses1%/1mm, overall/PTV_union.
- Raw simulated model codes: attention=Attention U-Net, deep=DeepLabV3+, swin=SwinUNETR, u=U-Net, proposed=UNODER.
- Clinical per-scan values have four image conditions per scan. Do not treat those rows, slices or repeated energy observations as independent patients.
