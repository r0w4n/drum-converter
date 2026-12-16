#!/usr/bin/env python3
"""Product taxonomy projection shared by the browser e2e evaluation tools.

The canonical table is ``demo/drum-converter-browser/src/adtof/taxonomy.json``,
which the browser MIDI path imports directly. This module is the single Python
reader of that table: ``analyze_e2e.py`` and ``aggregate_e2e.py`` must not
duplicate the mapping.

The product taxonomy is ``kick, snare, hihat, tom, cymbal``. ADTOF's CY+RD
activation is one explicit merged cymbal class, so reference crash and ride are
both folded into it. The benchmark ``DrumEvent`` vocabulary has no ``cymbal``
member, so the class is scored in the existing ``crash`` bucket and renamed back
to ``cymbal`` in the reported metrics. That alias is documented, not silent.
"""

from __future__ import annotations

import json
from pathlib import Path

from drum_bench.events import INSTRUMENTS, DrumEvent
from drum_bench.metrics import DEFAULT_ONSET_TOLERANCE, evaluate_transcription

TAXONOMY_PATH = Path(__file__).resolve().parents[1] / "src" / "adtof" / "taxonomy.json"


class TaxonomyError(ValueError):
    pass


def load_taxonomy(path: str | Path = TAXONOMY_PATH) -> dict:
    payload = json.loads(Path(path).read_text())
    for key in ("product_classes", "adtof_classes", "reference_aliases", "scoring_buckets"):
        if key not in payload:
            raise TaxonomyError(f"taxonomy is missing {key!r}")
    return payload


def product_class(instrument: str, taxonomy: dict | None = None) -> str:
    """Map a benchmark instrument to its product class.

    ``crash`` and ``ride`` both map to ``cymbal`` because ADTOF cannot tell them
    apart. ``tom`` stays the distinct generic tom class.
    """

    taxonomy = taxonomy or load_taxonomy()
    try:
        return str(taxonomy["reference_aliases"][instrument])
    except KeyError as exc:
        raise TaxonomyError(f"no product class for benchmark instrument {instrument!r}") from exc


def scoring_bucket(product: str, taxonomy: dict | None = None) -> str:
    taxonomy = taxonomy or load_taxonomy()
    bucket = str(taxonomy["scoring_buckets"].get(product, product))
    if bucket not in INSTRUMENTS:
        raise TaxonomyError(f"product class {product!r} has no benchmark scoring bucket")
    return bucket


def project_events(events: list[DrumEvent], taxonomy: dict | None = None) -> list[DrumEvent]:
    """Project benchmark events into the product classes' scoring buckets."""

    taxonomy = taxonomy or load_taxonomy()
    projected = [
        DrumEvent(
            onset=event.onset,
            instrument=scoring_bucket(product_class(event.instrument, taxonomy), taxonomy),
            velocity=event.velocity,
        )
        for event in events
    ]
    projected.sort(key=lambda event: (event.onset, event.instrument))
    return projected


def evaluate_product_transcription(
    predicted: list[DrumEvent],
    reference: list[DrumEvent],
    tolerance: float = DEFAULT_ONSET_TOLERANCE,
    taxonomy: dict | None = None,
) -> dict:
    """Evaluate with the product taxonomy and report product class names.

    The returned payload has the same shape as
    ``TranscriptionMetrics.to_dict()`` plus a ``taxonomy`` block. The cymbal
    bucket is renamed from ``crash`` to ``cymbal``; its ``scoring_bucket`` field
    records the internal alias.
    """

    taxonomy = taxonomy or load_taxonomy()
    metrics = evaluate_transcription(
        project_events(predicted, taxonomy),
        project_events(reference, taxonomy),
        tolerance=tolerance,
    )
    payload = metrics.to_dict()
    per_instrument = payload["per_instrument"]
    if "crash" in per_instrument:
        cymbal = per_instrument.pop("crash")
        cymbal["instrument"] = "cymbal"
        cymbal["scoring_bucket"] = "crash"
        per_instrument["cymbal"] = cymbal
    payload["per_instrument"] = dict(sorted(per_instrument.items()))
    payload["taxonomy"] = {
        "decision": taxonomy["decision"],
        "product_classes": taxonomy["product_classes"],
        "mapping": [
            {
                "adtof": entry["label"],
                "product": entry["product"],
                "gm_pitch": entry["gm_pitch"],
                "gm_name": entry["gm_name"],
            }
            for entry in taxonomy["adtof_classes"]
        ],
        "reference_aliases": taxonomy["reference_aliases"],
        "scoring_buckets": taxonomy["scoring_buckets"],
        "cymbal_policy": taxonomy["cymbal_policy"],
        "tom_policy": taxonomy["tom_policy"],
    }
    return payload
