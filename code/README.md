# UNODER model code

The released architecture retains the encoder, convolutional latent ODE and eight-block residual decoder parameter names used by the experiment checkpoints. The ODE derivative has two 3×3 convolution–BatchNorm–ReLU stages, a 1×1 convolution and a residual scale of 0.1. Forward integration uses RK4 at times [0, 1]. The discriminator is a three-scale PatchGAN.

## Install and run

Use Python 3.10 or newer. From this directory:

```sh
python -m pip install -r requirements.txt
python train.py --data-root /path/to/paired_slices --train-list train.txt --val-list val.txt --output runs/experiment --device cuda
python infer.py --input /path/to/slice.npy --weights runs/experiment --output prediction.npy --device cuda
```

For each sampling rate (1/16, 1/32, 1/64), train a separate model on the corresponding sparse inputs. Each manifest contains one relative path per line, using `case/scan/slice.npz`. Each NPZ contains float32 2D arrays `in_img` and `out_img` (paired simulated sparse CBCT and CT target). Training and validation case sets must be disjoint. An original object-dictionary NPY can be loaded with `--allow-legacy-pickle` only for trusted files. No patient data, split manifests or weights are included.

Preprocessing follows the original slice loader: float32, resize to 256×256 with Pillow LANCZOS if needed, no additional intensity normalization or clipping. Inputs must already use the experiment intensity scale; the decoder output uses sigmoid. This release does not implement projection simulation, DICOM import, spatial registration or TPS dose recalculation.

Training defaults follow the single-device experiment notebook: 150 epochs, batch 16, Adam (1e-4; betas 0.5/0.999), one discriminator step per generator step, LSGAN, and generator objective `2 L1 + 0.1 (1 − SSIM) + 0.05 adversarial`. SSIM uses Kornia's 11-pixel window. Best component checkpoints are chosen using validation batch-mean PSNR every two epochs. `last.pt` stores the final training state. The portable entry point additionally validates on an odd final epoch, uses explicit case-disjoint manifests and omits interactive notebook plotting. It is a cleaned implementation, not an exact replay of the historical dataset split. Published numerical records remain the original measured results.

Legacy compatible weights are three state dictionaries: `best_encoder.pth`, `best_odefunc.pth` and `best_decoder.pth`; inference accepts optional DDP `module.` prefixes and loads strictly. Training/inference use a single CPU or CUDA device, without distributed setup. A CPU run is suitable for checking the implementation; full training requires substantial compute. No clinical-use validation is implied.

## Gamma calculation and statistics

Install `requirements-gamma.txt` for the optional physical-grid calculation. `gamma_3d.py` takes numeric NPZ files with `dose_Gy` in (z,y,x) order and strictly increasing physical axes `z_mm`, `y_mm`, `x_mm`. Both doses must already share the same physical coordinate frame and dose convention. All supplied target masks must be on the reference dose grid; their union is computed internally. No images or masks are distributed here.

```sh
python -m pip install -r requirements-gamma.txt
python gamma_3d.py --reference reference.npz --evaluation evaluation.npz --masks targets.npz --case-code Example --view 32view --output gamma_case.csv
python summarize_gamma.py ../clinical/gamma_3pct2mm_per_case.csv summary_recomputed.csv
```

The gamma protocol is 3D global 3%/2 mm, reference Dmax normalization, 10% reference-dose cutoff, interpolation fraction 10, maximum gamma 1.1 and stop-on-pass. Nonfinite eligible voxels count as failures. The output contains counts and passing rates, not gamma means. Each published summary uses an equal-weight patient mean and sample SD/variance (ddof=1). The statistics script uses the Python standard library and can run without the model or gamma dependencies. It reproduces the released numerical summaries from anonymized voxel counts; reproducing the spatial gamma search additionally requires the underlying dose grids and masks.
