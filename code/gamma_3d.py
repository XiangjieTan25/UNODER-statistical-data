"""3D global gamma on physical rectilinear grids; default 3% / 2 mm."""
import argparse
import csv
from pathlib import Path
import numpy as np
import pymedphys


def load_grid(path):
    with np.load(path, allow_pickle=False) as f:
        dose = f['dose_Gy']
        axes = tuple(f[name] for name in ('z_mm', 'y_mm', 'x_mm'))
    if dose.shape != tuple(len(a) for a in axes) or not np.isfinite(dose).all():
        raise ValueError('Dose must be finite and match the (z, y, x) axis lengths')
    if any(a.ndim != 1 or not np.isfinite(a).all() or not (np.diff(a)>0).all() for a in axes):
        raise ValueError('Physical axes must be finite and strictly increasing')
    return axes, dose


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--evaluation', type=Path, required=True)
    p.add_argument('--masks', type=Path, help='NPZ of named binary masks on the reference grid')
    p.add_argument('--case-code', required=True)
    p.add_argument('--view', required=True)
    p.add_argument('--dose-percent', type=float, default=3.)
    p.add_argument('--distance-mm', type=float, default=2.)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error('Output already exists')
    ar, dr = load_grid(a.reference); ae, de = load_grid(a.evaluation)
    norm = float(dr.max())
    if norm <= 0 or a.dose_percent <= 0 or a.distance_mm <= 0:
        p.error('Reference maximum and criteria must be positive')
    eligible = dr >= .1 * norm
    regions = {'overall': np.ones(dr.shape, bool)}
    if a.masks:
        with np.load(a.masks, allow_pickle=False) as f:
            masks = []
            for name in f.files:
                mask = f[name]
                if mask.shape != dr.shape or not np.isin(mask, [0, 1]).all():
                    raise ValueError('Each mask must be binary and match the reference grid')
                if name in ('overall', 'PTV_union'):
                    raise ValueError('overall and PTV_union are reserved names')
                regions[name] = mask.astype(bool); masks.append(regions[name])
        if not masks:
            raise ValueError('Masks archive is empty')
        regions['PTV_union'] = np.logical_or.reduce(masks)
    gamma = pymedphys.gamma(ar, dr, ae, de, dose_percent_threshold=a.dose_percent,
        distance_mm_threshold=a.distance_mm, global_normalisation=norm, local_gamma=False,
        lower_percent_dose_cutoff=10, interp_fraction=10, max_gamma=1.1,
        skip_once_passed=True, ram_available=1024**3)
    rows = []
    for name, mask in regions.items():
        selection = eligible & mask
        denominator = int(selection.sum())
        passed = int(np.count_nonzero(selection & (gamma <= 1)))
        rows.append(dict(case_code=a.case_code, view=a.view, region=name,
            dose_percent=a.dose_percent, distance_mm=a.distance_mm,
            passing_rate_percent=100*passed/denominator if denominator else '',
            passed_voxels=passed, eligible_voxels=denominator,
            nonfinite_counted_failure=int(np.count_nonzero(selection & ~np.isfinite(gamma))),
            reference_Dmax_Gy=norm))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

if __name__ == '__main__':
    main()
