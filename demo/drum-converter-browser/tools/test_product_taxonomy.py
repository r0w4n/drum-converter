#!/usr/bin/env python3
"""Executed unit tests for the product taxonomy projection.

Run from this directory with the benchmark package on ``PYTHONPATH`` and the
pinned benchmark dependencies installed (numpy is imported by
``drum_bench.metrics``)::

    PYTHONPATH=../../../benchmark python3 -m unittest test_product_taxonomy -v

The fixtures are synthetic ``DrumEvent`` lists. They prove the documented
semantics rather than the measured F1 of any model:

- reference crash and ride pool into one reported ``cymbal`` class with summed
  support;
- a predicted GM 49 event (benchmark ``crash``) matches the pooled cymbal;
- tom stays a distinct generic class;
- the native crash/ride view is unchanged.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

BENCHMARK_ROOT = Path(__file__).resolve().parents[3] / "benchmark"
if str(BENCHMARK_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_ROOT))

from drum_bench.events import DrumEvent  # noqa: E402
from drum_bench.metrics import evaluate_transcription  # noqa: E402
from product_taxonomy import (  # noqa: E402
    evaluate_product_transcription,
    project_events,
)


class ProductTaxonomyTest(unittest.TestCase):
    def setUp(self) -> None:
        # GM 49 (ADTOF CY+RD) is benchmark instrument "crash"; there is no ride
        # prediction because ADTOF has no ride output.
        self.reference = [
            DrumEvent(onset=0.0, instrument="crash"),
            DrumEvent(onset=0.5, instrument="ride"),
            DrumEvent(onset=1.0, instrument="ride"),
            DrumEvent(onset=1.5, instrument="tom"),
            DrumEvent(onset=2.0, instrument="kick"),
        ]
        self.predicted = [
            DrumEvent(onset=0.0, instrument="crash"),
            DrumEvent(onset=0.52, instrument="crash"),
            DrumEvent(onset=1.48, instrument="tom"),
            DrumEvent(onset=2.0, instrument="kick"),
        ]

    def test_reference_crash_and_ride_pool_into_cymbal_with_summed_support(self) -> None:
        metrics = evaluate_product_transcription(self.predicted, self.reference)
        cymbal = metrics["per_instrument"]["cymbal"]

        self.assertEqual(cymbal["instrument"], "cymbal")
        self.assertEqual(cymbal["scoring_bucket"], "crash")
        self.assertEqual(cymbal["support"], 3)
        self.assertEqual(cymbal["predicted"], 2)
        self.assertEqual(cymbal["true_positives"], 2)
        self.assertEqual(cymbal["false_positives"], 0)
        self.assertEqual(cymbal["misses"], 1)
        self.assertNotIn("crash", metrics["per_instrument"])
        self.assertNotIn("ride", metrics["per_instrument"])

    def test_predicted_gm49_matches_pooled_cymbal(self) -> None:
        metrics = evaluate_product_transcription(self.predicted, self.reference)
        # Both GM 49 predictions are matched: the crash at 0.0 and the ride at
        # 0.5 (nearest predicted onset 0.52). The 1.0 ride is the only miss.
        self.assertEqual(metrics["per_instrument"]["cymbal"]["true_positives"], 2)

    def test_tom_stays_a_distinct_generic_class(self) -> None:
        metrics = evaluate_product_transcription(self.predicted, self.reference)
        tom = metrics["per_instrument"]["tom"]

        self.assertEqual(tom["support"], 1)
        self.assertEqual(tom["predicted"], 1)
        self.assertEqual(tom["true_positives"], 1)
        self.assertEqual(tom["false_positives"], 0)

    def test_native_view_is_unchanged(self) -> None:
        native = evaluate_transcription(self.predicted, self.reference).to_dict()
        per_instrument = native["per_instrument"]

        self.assertEqual(per_instrument["crash"]["support"], 1)
        self.assertEqual(per_instrument["crash"]["predicted"], 2)
        self.assertEqual(per_instrument["crash"]["true_positives"], 1)
        self.assertEqual(per_instrument["crash"]["false_positives"], 1)
        self.assertEqual(per_instrument["ride"]["support"], 2)
        self.assertEqual(per_instrument["ride"]["predicted"], 0)
        self.assertEqual(per_instrument["ride"]["misses"], 2)
        self.assertEqual(per_instrument["tom"]["support"], 1)

    def test_projection_uses_scoring_buckets_not_cymbal_events(self) -> None:
        projected = project_events(self.reference)

        # DrumEvent validates against the benchmark vocabulary, which has no
        # "cymbal" member: the documented alias scores cymbal in "crash".
        self.assertEqual(
            [event.instrument for event in projected],
            ["crash", "crash", "crash", "tom", "kick"],
        )
        self.assertNotIn("cymbal", {event.instrument for event in projected})


if __name__ == "__main__":
    unittest.main()
