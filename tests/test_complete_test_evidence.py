"""Validate supplemental measurement and baseline reporting on synthetic masks."""
import numpy as np
from src.complete_test_evidence import baseline_row, write_rows
from src.morphology import measure


def test_baseline_row():
    mask = np.array([[1,0,0],[0,0,0],[0,0,1]], dtype=bool)
    row = baseline_row(mask, mask, 3, {'image':'sample'}, 'test', 1.0)
    assert row['iou'] == row['dice'] == 1
    assert row['predicted_count'] == 2
    assert row['absolute_count_error'] == 1
    assert row['signed_count_error'] == -1


def test_component_measurements():
    mask = np.array([[1,1,0],[0,0,0],[0,0,1]], dtype=bool)
    result = measure(mask)
    assert result['area'] == 3
    assert result['objects'][0]['bbox'] == [0,0,2,1]
    assert sum(o['area'] for o in result['objects']) == 3


def test_empty_object_csv(tmp_path):
    path = tmp_path/'empty.csv'
    write_rows(path, [], ['image','area'])
    assert path.read_text().strip() == 'image,area'
