from operator import attrgetter
from unittest import mock
import datetime

import numpy as np
import pytest

from .. import distance
from ..distance import DistanceHypothesiser
from ...models.measurement.linear import LinearGaussian
from ...models.measurement.nonlinear import CartesianToBearingRange
from ...models.transition.linear import CombinedLinearGaussianTransitionModel, ConstantVelocity
from ...predictor.kalman import ExtendedKalmanPredictor, KalmanPredictor
from ...types.detection import Detection
from ...types.state import GaussianState
from ...types.track import Track
from ...updater.kalman import ExtendedKalmanUpdater, KalmanUpdater
from ... import measures


@pytest.mark.parametrize('predict_with_measurements', [True, False])
def test_mahalanobis(predictor, updater, predict_with_measurements):

    timestamp = datetime.datetime.now()
    track = Track([GaussianState(np.array([[0]]), np.array([[1]]), timestamp)])
    detection1 = Detection(np.array([[2]]))
    detection2 = Detection(np.array([[3]]))
    detection3 = Detection(np.array([[10]]))
    detections = {detection1, detection2, detection3}

    measure = measures.Mahalanobis()
    hypothesiser = DistanceHypothesiser(
        predictor, updater, measure=measure, missed_distance=3,
        predict_with_measurements=predict_with_measurements)

    hypotheses = hypothesiser.hypothesise(track, detections, timestamp)

    # There are 3 hypotheses - Detection 1, Detection 2, Missed Detection
    assert len(hypotheses) == 3

    # And not detection3
    assert detection3 not in {hypothesis.measurement
                              for hypothesis in hypotheses}

    # There is a missed detection hypothesis
    assert any(not hypothesis.measurement for hypothesis in hypotheses)

    # Each hypothesis has a distance attribute
    assert all(hypothesis.distance >= 0 for hypothesis in hypotheses)

    # The hypotheses are sorted correctly
    assert min(hypotheses, key=attrgetter('distance')) is hypotheses[0]


def test_distance_include_all(predictor, updater):

    timestamp = datetime.datetime.now()
    track = Track([GaussianState(np.array([[0]]), np.array([[1]]), timestamp)])
    detection1 = Detection(np.array([[2]]))
    detection2 = Detection(np.array([[3]]))
    detection3 = Detection(np.array([[10]]))
    detections = {detection1, detection2, detection3}

    measure = measures.Mahalanobis()
    hypothesiser = DistanceHypothesiser(
        predictor, updater, measure=measure, missed_distance=1,
        include_all=True)

    hypotheses = hypothesiser.hypothesise(track, detections, timestamp)

    # There are 4 hypotheses - Detections and Missed Detection
    assert len(hypotheses) == 4

    # detection3 is beyond missed distance and largest distance (last
    # hypothesis in list)
    last_hypothesis = hypotheses[-1]
    assert last_hypothesis.measurement is detection3
    assert last_hypothesis.distance > hypothesiser.missed_distance


def _kalman_scene(n_detections=12):
    """Kalman predictor/updater, a track, and detections at two timestamps from two models."""
    transition_model = CombinedLinearGaussianTransitionModel(
        [ConstantVelocity(0.05), ConstantVelocity(0.05)])
    model1 = LinearGaussian(4, [0, 2], np.array([[5., 2.], [2., 5.]]))
    model2 = LinearGaussian(4, [0, 2], np.diag([1., 20.]))
    predictor = KalmanPredictor(transition_model)
    updater = KalmanUpdater(model1)
    timestamp = datetime.datetime(2026, 1, 1)
    track = Track([GaussianState(
        np.array([[0.], [1.], [0.], [-1.]]),
        np.array([[4., 0.5, 1., 0.], [0.5, 1., 0., 0.], [1., 0., 4., 0.5], [0., 0., 0.5, 1.]]),
        timestamp - datetime.timedelta(seconds=1))])
    rng = np.random.default_rng(1)
    detections = {
        Detection(rng.normal(scale=3., size=(2, 1)),
                  timestamp=timestamp + datetime.timedelta(seconds=0.5 * (n % 2)),
                  measurement_model=[model1, model2, None][n % 3])
        for n in range(n_detections)}
    return predictor, updater, track, detections, timestamp


@pytest.mark.parametrize('measure', [
    measures.Euclidean(), measures.EuclideanWeighted(weighting=np.array([1., 3.])),
    measures.SquaredMahalanobis(), measures.Mahalanobis(), measures.Mahalanobis(mapping=[1]),
    measures.SquaredMahalanobis(state_covar_inv_cache_size=0)])
def test_distance_per_detection(measure):
    # Detections sharing a measurement prediction are measured together: each distance must
    # still be the measure of that detection alone.
    predictor, updater, track, detections, timestamp = _kalman_scene()
    hypothesiser = DistanceHypothesiser(predictor, updater, measure=measure, include_all=True)

    hypotheses = hypothesiser.hypothesise(track, detections, timestamp)

    assert len(hypotheses) == len(detections) + 1
    assert {hypothesis.measurement for hypothesis in hypotheses if hypothesis} == detections
    for hypothesis in hypotheses:
        if hypothesis:
            assert hypothesis.measurement_prediction is updater.predict_measurement(
                hypothesis.prediction, hypothesis.measurement.measurement_model)
            expected = measure(hypothesis.measurement_prediction, hypothesis.measurement)
            assert np.ndim(hypothesis.distance) == 0
            assert hypothesis.distance == pytest.approx(expected, rel=1e-12)
    distances = [hypothesis.distance for hypothesis in hypotheses]
    assert distances == sorted(distances)


def test_distance_stacked_calls(monkeypatch):
    # One measure call per measurement prediction (timestamp and model)
    calls = []

    class RecordingMahalanobis(measures.Mahalanobis):
        def __call__(self, state1, state2):
            calls.append(state2.state_vector.shape[1])
            return super().__call__(state1, state2)

    monkeypatch.setattr(
        distance, '_STACKABLE_MEASURE_CALLS',
        distance._STACKABLE_MEASURE_CALLS | {RecordingMahalanobis.__call__})
    predictor, updater, track, detections, timestamp = _kalman_scene(n_detections=30)
    hypothesiser = DistanceHypothesiser(
        predictor, updater, measure=RecordingMahalanobis(), include_all=True)

    hypothesiser.hypothesise(track, detections, timestamp)

    # 2 timestamps x 3 measurement models (model1, model2, None): 6 groups of 5
    assert calls == [5] * 6


def test_distance_measure_override():
    # A measure subclass overriding __call__ is never given stacked states
    shapes = []

    class DoubledMahalanobis(measures.Mahalanobis):
        def __call__(self, state1, state2):
            shapes.append(state2.state_vector.shape)
            return 2 * super().__call__(state1, state2)

    predictor, updater, track, detections, timestamp = _kalman_scene()
    hypothesiser = DistanceHypothesiser(
        predictor, updater, measure=DoubledMahalanobis(), include_all=True)

    hypotheses = hypothesiser.hypothesise(track, detections, timestamp)

    assert len(shapes) == len(detections)
    assert all(shape == (2, 1) for shape in shapes)
    for hypothesis in hypotheses:
        if hypothesis:
            assert hypothesis.distance == pytest.approx(2 * measures.Mahalanobis()(
                hypothesis.measurement_prediction, hypothesis.measurement))


def test_distance_predictor_called_per_detection(predictor, updater):
    # Predictor and updater are still called for every detection (they may not cache)
    timestamp = datetime.datetime.now()
    track = Track([GaussianState(np.array([[0]]), np.array([[1]]), timestamp)])
    detections = {Detection(np.array([[value]]), timestamp=timestamp) for value in range(5)}
    with mock.patch.object(predictor, 'predict', wraps=predictor.predict) as predict, \
            mock.patch.object(updater, 'predict_measurement',
                              wraps=updater.predict_measurement) as predict_measurement:
        hypothesiser = DistanceHypothesiser(
            predictor, updater, measure=measures.Mahalanobis(), include_all=True)
        hypotheses = hypothesiser.hypothesise(track, detections, timestamp)

    assert predict.call_count == len(detections) + 1
    assert predict_measurement.call_count == len(detections)
    assert len(hypotheses) == len(detections) + 1


def test_distance_bearing_wrap():
    # Stacked bearings keep their angle wrapping across +-pi
    measurement_model = CartesianToBearingRange(4, [0, 2], np.diag([0.01, 1.]))
    timestamp = datetime.datetime(2026, 1, 1)
    track = Track([GaussianState(np.array([[-50.], [0.], [0.01], [0.]]),
                                 np.diag([1., 0.1, 1., 0.1]), timestamp)])
    detections = {
        Detection(measurement_model.function(
            GaussianState(np.array([[-50.], [0.], [y], [0.]]), np.eye(4))),
            timestamp=timestamp, measurement_model=measurement_model)
        for y in (-0.02, 0.02, -0.03)}
    hypothesiser = DistanceHypothesiser(
        ExtendedKalmanPredictor(CombinedLinearGaussianTransitionModel(
            [ConstantVelocity(0.05), ConstantVelocity(0.05)])),
        ExtendedKalmanUpdater(measurement_model), measure=measures.Mahalanobis())

    hypotheses = hypothesiser.hypothesise(track, detections, timestamp)

    assert len(hypotheses) == 4
    assert all(hypothesis.distance < 1 for hypothesis in hypotheses if hypothesis)
