"""Tests for static concurrency features and detection/localization metrics."""

import pytest

from race_detector.features import extract_concurrency_features
from race_detector.metrics import compute_detection_metrics, compute_line_localization_metrics


def test_extract_concurrency_features_openmp_and_pthreads() -> None:
    omp_code = """
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        #pragma omp critical
        total += i;
    }
    """
    feats = extract_concurrency_features(omp_code)
    assert feats["omp_directives"] == 2.0
    assert feats["omp_parallel"] == 1.0
    assert feats["omp_sync"] == 1.0
    assert feats["sync_to_concurrency_ratio"] == pytest.approx(1.0)

    pthread_code = """
    pthread_create(&t1, NULL, worker, NULL);
    pthread_mutex_lock(&lock);
    shared++;
    pthread_mutex_unlock(&lock);
    pthread_join(t1, NULL);
    """
    pfeats = extract_concurrency_features(pthread_code)
    assert pfeats["pthread_spawn_join"] == 2.0
    assert pfeats["pthread_mutex_ops"] == 2.0
    assert pfeats["sync_to_concurrency_ratio"] == pytest.approx(1.0)


def test_detection_metrics_standard_and_single_class() -> None:
    res = compute_detection_metrics([1, 0, 1, 0], [1, 0, 0, 0], [0.9, 0.1, 0.4, 0.2])
    assert res["accuracy"] == pytest.approx(0.75)
    assert res["precision"] == pytest.approx(1.0)
    assert res["recall"] == pytest.approx(0.5)
    assert res["roc_auc"] == pytest.approx(1.0)
    assert res["confusion_matrix"] == [[2, 0], [1, 1]]

    single_class = compute_detection_metrics([0, 0], [0, 1], [0.2, 0.8])
    assert single_class["roc_auc"] is None
    assert single_class["pr_auc"] is None


def test_line_localization_metrics() -> None:
    res = compute_line_localization_metrics([10, 12], [12, 14, 15], k=2)
    assert res["iou"] == pytest.approx(0.25)
    assert res["precision"] == pytest.approx(1 / 3)
    assert res["recall"] == pytest.approx(0.5)
    assert res["top_k_hit"] == pytest.approx(1.0)

    empty = compute_line_localization_metrics([], [])
    assert empty["iou"] == pytest.approx(1.0)
