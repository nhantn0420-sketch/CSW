import math

import numpy as np
import pytest

from yelp_regression.metrics import full_report, regression_metrics, trainer_compute_metrics


def test_reference_example():
    m = regression_metrics([1, 3, 5], [2, 3, 4])
    assert m["mae"] == pytest.approx(2 / 3)
    assert m["mse"] == pytest.approx(2 / 3)
    assert m["rmse"] == pytest.approx(math.sqrt(2 / 3))
    assert m["r2"] == pytest.approx(0.75)
    assert m["n"] == 3


def test_r2_can_be_negative_and_undefined():
    assert regression_metrics([1, 2, 3], [3, 3, 0])["r2"] < 0
    m = regression_metrics([4, 4, 4], [3, 4, 5])
    assert m["r2"] is None and "zero variance" in m["r2_note"]


def test_batch_size_one():
    m = regression_metrics([3.0], [3.5])
    assert m["mae"] == pytest.approx(0.5) and m["r2"] is None


def test_column_vector_predictions_accepted():
    m = regression_metrics(np.array([1.0, 5.0]), np.array([[1.0], [5.0]]))
    assert m["mae"] == 0.0


@pytest.mark.parametrize("pred", [[1.0, 2.0], [1.0, 2.0, 3.0, 4.0]])
def test_shape_mismatch_raises(pred):
    with pytest.raises(ValueError, match="Shape mismatch"):
        regression_metrics([1.0, 2.0, 3.0], pred)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_raises(bad):
    with pytest.raises(ValueError, match="NaN/Inf"):
        regression_metrics([1.0, 2.0], [1.0, bad])
    with pytest.raises(ValueError, match="NaN or Inf"):
        regression_metrics([1.0, bad], [1.0, 2.0])


def test_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        regression_metrics([], [])


def test_full_report_raw_vs_clipped_and_by_rating():
    y = [1, 1, 5, 5, 3]
    p = [0.0, 1.5, 6.0, 4.0, 3.0]
    rep = full_report(y, p)
    assert rep["raw"]["mae"] == pytest.approx((1 + 0.5 + 1 + 1 + 0) / 5)
    assert rep["clipped"]["mae"] == pytest.approx((0 + 0.5 + 0 + 1 + 0) / 5)
    assert rep["out_of_range_rate"] == pytest.approx(2 / 5)
    assert rep["below_min_rate"] == pytest.approx(1 / 5) and rep["above_max_rate"] == pytest.approx(1 / 5)
    by = {r["rating"]: r for r in rep["by_rating"]}
    assert by[1.0]["n"] == 2 and by[1.0]["mean_signed_residual"] == pytest.approx(-0.25)
    assert by[5.0]["mae"] == pytest.approx(1.0)
    assert rep["within_0_5"] == pytest.approx(2 / 5)
    assert rep["within_1_0"] == pytest.approx(1.0)
    assert rep["metric_version"] == "1.0"


def test_trainer_compute_metrics_shapes():
    class EP:
        predictions = np.array([[1.0], [3.0], [5.0]])
        label_ids = np.array([1.0, 3.0, 4.0])

    out = trainer_compute_metrics(EP())
    assert out["mae"] == pytest.approx(1 / 3)
    assert set(out) == {"mae", "mse", "rmse", "r2"}
