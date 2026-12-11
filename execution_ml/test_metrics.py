import numpy as np
import pytest
from execution_ml.run import scores, calibrate, sigmoid


def test_tied_probabilities_and_calibration():
    y = np.array([1.0, 0.0, 0.0, 1.0])
    p = np.repeat(0.31, 4)
    assert scores(y, p)[0]["average_precision"] == pytest.approx(y.mean())
    logodds = np.array([-5.0, -2.0, 2.0, 3.0])
    assert sigmoid(logodds + calibrate(logodds, y)).mean() == pytest.approx(y.mean())
