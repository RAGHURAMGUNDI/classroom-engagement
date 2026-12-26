"""Matching and scoring logic of the classroom-image benchmark (no model, no real images)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import classroom_images as ci  # noqa: E402


def test_yolo_labels_and_duplicate_merge(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("0 0.5 0.5 0.2 0.4\n3 0.5 0.5 0.2 0.4\n1 0.1 0.1 0.1 0.1\n")
    boxes = ci.read_yolo_labels(p, 100, 100, classes=[0, 3])
    assert len(boxes) == 2 and np.allclose(boxes[0], [40, 30, 60, 70])
    assert len(ci.merge_duplicates(boxes)) == 1      # same student labelled twice counts once


def test_anchor_prefers_shoulders_then_nose():
    k = np.zeros((17, 2)); s = np.zeros(17)
    k[5], k[6], s[5], s[6] = (10, 20), (30, 20), 0.9, 0.9
    assert ci.anchor(k, s) == [20.0, 20.0]
    s[5] = 0.1; k[0], s[0] = (50, 5), 0.8
    assert ci.anchor(k, s) == [50.0, 5.0]


def test_one_to_one_matching_and_counts():
    gts = [[0, 0, 20, 20], [30, 0, 50, 30], [100, 100, 200, 250]]
    anchors = [[10, 10], [11, 11], [40, 15], [500, 500]]   # two anchors in box 0, one stray
    r = ci.evaluate_image(anchors, gts)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 2, 1)
    assert r["by_size"]["small_lt40px"] == [2, 2]
    assert r["by_size"]["large_gt100px"] == [0, 1]


def test_precision_only_when_labels_are_exhaustive():
    rows = [ci.evaluate_image([[10, 10]], [[0, 0, 20, 20], [30, 0, 50, 30]])]
    assert isinstance(ci.summarise(rows, exhaustive=False)["precision"], str)
    s = ci.summarise(rows, exhaustive=True)
    assert s["precision"] == 1.0 and s["recall"] == 0.5 and s["count_mae_per_image"] == 1.0


def test_count_csv_reading_skips_null(tmp_path):
    (tmp_path / "d1").mkdir()
    (tmp_path / "d1" / "labels.csv").write_text("image_name,people_count\na.jpg,12\nb.jpg,NULL\nc.jpg,3\n")
    assert ci.read_count_csvs(tmp_path) == {"a.jpg": 12.0, "c.jpg": 3.0}


def test_count_summary():
    s = ci.summarise_counts([(10, 12), (3, 3), (40, 35)])
    assert s["images"] == 3 and abs(s["count_mae"] - 7 / 3) < 1e-3
    assert s["within_1"] == round(1 / 3, 3)
    assert s["by_labelled_count"]["31+"]["count_bias"] == 5.0


def test_voc_heads_and_head_anchor(tmp_path):
    x = tmp_path / "a.xml"
    x.write_text("<annotation><object><name>person</name><bndbox><xmin>10</xmin><ymin>10</ymin>"
                 "<xmax>30</xmax><ymax>34</ymax></bndbox></object></annotation>")
    assert ci.read_voc_labels(x) == [[10.0, 10.0, 30.0, 34.0]]
    k = np.zeros((17, 2)); s = np.zeros(17)
    k[0], k[1], k[2], s[0], s[1], s[2] = (20, 22), (16, 18), (24, 18), .9, .9, .9
    assert ci.head_anchor(k, s) == [20.0, 58 / 3]
    assert ci.expand([[0, 0, 10, 20]], 0.5) == [[-2.5, -5.0, 12.5, 25.0]]
