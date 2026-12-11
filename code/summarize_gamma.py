"""Recompute patient-level gamma summaries from published integer voxel counts."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, variance


def summarize(rows):
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        group = tuple(row[k] for k in ['view', 'region', 'dose_percent', 'distance_mm'])
        key = (row['case_code'], *group)
        if key in seen:
            raise ValueError('Duplicate case/condition/region; do not pool repeated scans as independent patients')
        seen.add(key)
        den, passed = int(row['eligible_voxels']), int(row['passed_voxels'])
        if not 0 <= passed <= den:
            raise ValueError('Invalid passing/eligible counts')
        if den == 0:
            continue
        value = 100.*passed/den
        if abs(value-float(row['passing_rate_percent'])) > 1e-10:
            raise ValueError('Stored rate differs from integer count calculation')
        groups[group].append(value)
    result = []
    for (view, region, dp, dm), values in sorted(groups.items()):
        var = variance(values) if len(values)>1 else None
        result.append(dict(view=view, region=region, dose_percent=dp, distance_mm=dm,
            patients=len(values), mean_passing_rate_percent=mean(values),
            sample_variance=var if var is not None else '', sample_SD=var**.5 if var is not None else ''))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error('Output already exists')
    with a.input.open(encoding='utf-8-sig') as f:
        result = summarize(list(csv.DictReader(f)))
    if not result:
        p.error('No eligible records')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(result[0])); w.writeheader(); w.writerows(result)

if __name__ == '__main__':
    main()
