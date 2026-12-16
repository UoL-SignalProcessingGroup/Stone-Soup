import numpy as np

from .base import Hypothesiser
from ..base import Property
from ..measures import Measure, Euclidean, EuclideanWeighted, SquaredMahalanobis, Mahalanobis
from ..predictor import Predictor
from ..types.array import StateVectors
from ..types.detection import MissedDetection
from ..types.hypothesis import SingleDistanceHypothesis
from ..types.multihypothesis import MultipleHypothesis
from ..types.state import State
from ..updater import Updater

#: Measure ``__call__`` implementations known to accept a ``state2`` holding several state
#: vectors as columns (shape (n, m)) and to return one distance per column, each equal to the
#: distance computed for that column on its own. Matched by the method itself, not by class, so
#: a subclass that overrides ``__call__`` is measured one detection at a time.
_STACKABLE_MEASURE_CALLS = frozenset({
    Euclidean.__call__, EuclideanWeighted.__call__,
    SquaredMahalanobis.__call__, Mahalanobis.__call__})

#: Smallest group of detections measured in one call: below this, building the stacked state
#: costs about as much as the separate measure calls it saves.
_MIN_STACKED = 3


class DistanceHypothesiser(Hypothesiser):
    """Prediction Hypothesiser based on a Measure

    Generate track predictions at detection times and score each hypothesised
    prediction-detection pair using the distance of the supplied
    :class:`~.Measure` class.
    """

    predictor: Predictor = Property(doc="Predict tracks to detection times")
    updater: Updater = Property(doc="Updater used to get measurement prediction")
    measure: Measure = Property(
        doc="Measure class used to calculate the distance between two states.")
    missed_distance: float = Property(
        default=float('inf'),
        doc="Distance for a missed detection. Default is set to infinity")
    include_all: bool = Property(
        default=False,
        doc="If `True`, hypotheses beyond missed distance will be returned. Default `False`")
    predict_with_measurements: bool = Property(
        default=False,
        doc="Whether to pass measurement/detection to the predictor. Default `False`"
    )

    def hypothesise(self, track, detections, timestamp, **kwargs):
        """ Evaluate and return all track association hypotheses.

        For a given track and a set of N available detections, return a
        MultipleHypothesis object with N+1 detections (first detection is
        a 'MissedDetection'), each with an associated distance measure..

        Parameters
        ----------
        track : Track
            The track object to hypothesise on
        detections : set of :class:`~.Detection`
            The available detections
        timestamp : datetime.datetime
            A timestamp used when evaluating the state and measurement
            predictions. Note that if a given detection has a non empty
            timestamp, then prediction will be performed according to
            the timestamp of the detection.

        Returns
        -------
        : :class:`~.MultipleHypothesis`
            A container of :class:`~SingleDistanceHypothesis` objects

        """
        hypotheses = list()

        # Common state & measurement prediction
        prediction = self.predictor.predict(track, timestamp=timestamp, **kwargs)
        # Missed detection hypothesis with distance as 'missed_distance'
        hypotheses.append(
            SingleDistanceHypothesis(
                prediction,
                MissedDetection(timestamp=timestamp),
                self.missed_distance
                ))

        # Predictions and measurement predictions for each detection. The predictor and updater
        # are called once per detection, in order, as they may not cache their results.
        candidates = list()
        for detection in detections:

            # Re-evaluate prediction
            if self.predict_with_measurements:
                prediction = self.predictor.predict(
                    track, timestamp=detection.timestamp, measurement=detection, **kwargs)
            else:
                prediction = self.predictor.predict(
                    track, timestamp=detection.timestamp, **kwargs)

            # Compute measurement prediction
            measurement_prediction = self.updater.predict_measurement(
                prediction, detection.measurement_model, **kwargs)
            candidates.append((detection, prediction, measurement_prediction))

        # Distance measure, for each detection
        distances = self._distances(candidates)

        for (detection, prediction, measurement_prediction), distance in zip(
                candidates, distances):
            if self.include_all or distance < self.missed_distance:
                # True detection hypothesis
                hypotheses.append(
                    SingleDistanceHypothesis(
                        prediction,
                        detection,
                        distance,
                        measurement_prediction))

        return MultipleHypothesis(sorted(hypotheses, reverse=True))

    def _distances(self, candidates):
        """Distance between each detection and its measurement prediction.

        Where the measure accepts stacked states (see ``_STACKABLE_MEASURE_CALLS``), the
        detections that share a measurement prediction (as cached predictors and updaters
        return for detections with the same timestamp and measurement model) are measured in
        one call; otherwise, and for groups smaller than ``_MIN_STACKED``, the measure is called
        per detection.
        """
        if len(candidates) < _MIN_STACKED \
                or type(self.measure).__call__ not in _STACKABLE_MEASURE_CALLS:
            return [self.measure(measurement_prediction, detection)
                    for detection, _, measurement_prediction in candidates]

        # Group candidate indices by measurement prediction (by identity)
        groups = dict()
        for index, (_, _, measurement_prediction) in enumerate(candidates):
            groups.setdefault(id(measurement_prediction), []).append(index)

        distances = [None] * len(candidates)
        for indices in groups.values():
            measurement_prediction = candidates[indices[0]][2]
            if len(indices) >= _MIN_STACKED:
                state_vectors = [getattr(candidates[index][0], 'mean',
                                         candidates[index][0].state_vector)
                                 for index in indices]
                shapes = {vector.shape for vector in state_vectors}
                if len(shapes) == 1 and len(shape := shapes.pop()) == 2 and shape[1] == 1:
                    stacked = State(np.hstack(state_vectors).view(StateVectors))
                    group_distances = np.atleast_1d(
                        self.measure(measurement_prediction, stacked))
                    for index, distance in zip(indices, group_distances):
                        distances[index] = distance
                    continue
            for index in indices:
                distances[index] = self.measure(measurement_prediction, candidates[index][0])
        return distances
