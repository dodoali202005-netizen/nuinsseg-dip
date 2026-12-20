"""Export missing held-out baseline and object evidence without changing official results."""
import csv
import hashlib
import json
import time

import numpy as np
from src.baselines import trivial_baseline, simple_baseline
from src.data import load_image, load_mask, load_instance_mask
from src.evaluate import verify_split, summarize, CONFIG, EXP
from src.metrics import iou, dice, instance_count
from src.morphology import measure
from src.optimize_pipelines import run_candidate


def write_rows(path, rows, fields=None):
    """Write a CSV with a header even when an object table is empty."""
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def baseline_row(mask, gt, true_count, identity, method, runtime):
    """Calculate segmentation and connected-component count metrics."""
    count = measure(mask)['count']
    return dict(identity, method=method, iou=iou(mask, gt), dice=dice(mask, gt),
                true_count=true_count, predicted_count=count,
                absolute_count_error=abs(count-true_count),
                signed_count_error=count-true_count, runtime_ms=runtime)


def main():
    """Validate frozen outputs and export supplemental tables for the exact test split."""
    test = verify_split()
    config = json.loads(CONFIG.read_text())
    protected = [CONFIG, EXP/'final_test_per_image.csv', EXP/'final_test_summary.csv',
                 EXP/'worst_20_test_images.csv', EXP/'experiment_log.csv']
    hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    with protected[1].open(newline='', encoding='utf-8') as stream:
        official = {(r['organ'], r['image']): r for r in csv.DictReader(stream)}
    baseline_rows, image_rows, object_rows = [], [], []
    for record in test:
        identity = dict(organ=record['organ'], image=record['image'].name)
        old = official[(identity['organ'], identity['image'])]
        gray = load_image(record['image'], 'gray')
        gt = load_mask(record['mask'])
        labels = record['image'].parent.parent/'label masks modify'/(
            record['image'].stem+'.tif')
        true_count = instance_count(load_instance_mask(labels))
        for name, fn in [('trivial_t127', trivial_baseline), ('otsu_open3', simple_baseline)]:
            start = time.perf_counter()
            mask = fn(gray)
            runtime = (time.perf_counter()-start)*1000
            baseline_rows.append(baseline_row(mask, gt, true_count, identity, name, runtime))
        stages, _ = run_candidate(gray, 'C', config)
        pred = stages['mask'].astype(bool)
        m = measure(pred)
        if not (np.isclose(iou(pred, gt), float(old['iou']), atol=1e-9, rtol=0)
                and np.isclose(dice(pred, gt), float(old['dice']), atol=1e-9, rtol=0)
                and m['count'] == int(old['predicted_count'])
                and true_count == int(old['true_count'])
                and m['area'] == int(old['true_positive_pixels'])
                + int(old['false_positive_pixels'])):
            raise RuntimeError(f'Frozen result mismatch: {identity}')
        image_rows.append(dict(
            identity,
            predicted_count=m['count'],
            foreground_area=m['area'],
            true_count=true_count,
            decision_rule='8-connected foreground components',
        ))
        for obj in m['objects']:
            x0,y0,x1,y1 = obj['bbox']
            object_rows.append(dict(identity, label=obj['label'], area=obj['area'],
                                    x_min=x0,y_min=y0,x_max_exclusive=x1,y_max_exclusive=y1))
    summaries = []
    for name in ('trivial_t127','otsu_open3','frozen_C'):
        rows = [r for r in baseline_rows if r['method']==name] if name!='frozen_C' else [
            {k: (v if k in ('organ','image') else float(v)) for k,v in r.items()}
            for r in official.values()]
        best = max(rows,key=lambda r:r['iou']); worst = min(rows,key=lambda r:r['iou'])
        summaries.append(dict(method=name, **summarize(rows), best_image=best['image'],
                              best_organ=best['organ'], worst_image=worst['image'],
                              worst_organ=worst['organ']))
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in hashes.items())
    write_rows(EXP/'test_baselines_per_image.csv', baseline_rows)
    write_rows(EXP/'test_baselines_comparison.csv', summaries)
    write_rows(EXP/'test_image_measurements.csv', image_rows)
    write_rows(
        EXP/'test_component_measurements.csv',
        object_rows,
        [
            'organ', 'image', 'label', 'area',
            'x_min', 'y_min', 'x_max_exclusive', 'y_max_exclusive',
        ],
    )
    print(f'PASS: {len(image_rows)} images, {len(baseline_rows)} baseline rows, '
          f'{len(object_rows)} objects; protected artifacts unchanged.')


if __name__ == '__main__':
    main()
