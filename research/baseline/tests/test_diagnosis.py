from __future__ import annotations

from diagnose_transcription import (
    BASE_VARIANTS,
    HYPOTHESIS_VARIANTS,
    PRIMARY_VARIANTS,
    _aggregate_crash_band,
    _hypothesis_summary,
    _snare_residual,
    _variant_names,
)


def _per_class(snare: dict[str, float], crash: dict[str, float] | None = None) -> dict:
    crash = crash or {name: 0.0 for name in snare}
    return {
        name: {
            "SD": {"native_f1": snare[name]},
            "CY+RD": {"native_f1": crash[name]},
        }
        for name in snare
    }


def _activation(snare: dict[str, int], crash: dict[str, int] | None = None) -> dict:
    crash = crash or {name: 0 for name in snare}
    return {
        name: {
            "SD": {"frames_above_threshold": snare[name]},
            "CY+RD": {"frames_above_threshold": crash[name]},
        }
        for name in snare
    }


def _band(values: dict[str, float]) -> dict:
    return {name: {"band_to_total_db": value} for name, value in values.items()}


def test_variant_names_adds_hypothesis_only_when_requested() -> None:
    assert _variant_names(False) == BASE_VARIANTS
    assert _variant_names(True) == BASE_VARIANTS + HYPOTHESIS_VARIANTS
    assert PRIMARY_VARIANTS == ("mixture", "demucs", "oracle")


def test_snare_classified_as_explained_when_demucs_matches_oracle() -> None:
    snare = {"mixture": 0.4, "demucs": 0.5, "oracle": 0.505}
    result = _snare_residual(_per_class(snare), _activation({k: 10 for k in snare}), _band({k: -6.0 for k in snare}))
    assert result["classification"] == "no residual separation damage beyond level/taxonomy"


def test_snare_reports_separation_damage_when_mixture_is_equally_weak() -> None:
    snare = {"mixture": 0.29, "demucs": 0.28, "oracle": 0.5}
    result = _snare_residual(_per_class(snare), _activation({k: 10 for k in snare}), _band({k: -6.0 for k in snare}))
    assert result["classification"] == "separation damage remains"
    assert "model limitation" in result["explanation"]


def test_snare_classified_as_separation_damage_when_demucs_trails_both() -> None:
    snare = {"mixture": 0.4, "demucs": 0.28, "oracle": 0.5}
    result = _snare_residual(_per_class(snare), _activation({k: 10 for k in snare}), _band({k: -6.0 for k in snare}))
    assert result["classification"] == "separation damage remains"
    assert result["demucs_minus_oracle"] < 0


def test_hypothesis_not_supported_when_nothing_recovers() -> None:
    names = PRIMARY_VARIANTS + HYPOTHESIS_VARIANTS
    per_class = _per_class({name: 0.1 for name in names})
    activation = _activation({name: 100 for name in names})
    result = _hypothesis_summary(per_class, activation, _band({name: -6.0 for name in names}))
    assert all(not pair["recovered"] for pair in result["pairs"])
    assert "does not explain" in result["conclusion"]


def test_hypothesis_supported_by_model_rate_stem() -> None:
    names = PRIMARY_VARIANTS + HYPOTHESIS_VARIANTS
    crash = {name: 0.1 for name in names}
    crash["demucs_44k"] = 0.3
    per_class = _per_class({name: 0.1 for name in names}, crash)
    activation = _activation({name: 100 for name in names})
    result = _hypothesis_summary(per_class, activation, _band({name: -6.0 for name in names}))
    assert any(pair["recovered"] for pair in result["pairs"] if pair["treatment"] == "demucs_44k")
    assert "Keeping the Demucs stem" in result["conclusion"]


def test_hypothesis_only_roundtrip_recovers_is_not_enough() -> None:
    names = PRIMARY_VARIANTS + HYPOTHESIS_VARIANTS
    crash = {name: 0.1 for name in names}
    crash["mixture_roundtrip"] = 0.3
    per_class = _per_class({name: 0.1 for name in names}, crash)
    activation = _activation({name: 100 for name in names})
    result = _hypothesis_summary(per_class, activation, _band({name: -6.0 for name in names}))
    assert "not sufficient" in result["conclusion"]


def test_aggregate_crash_band_means_across_tracks() -> None:
    tracks = [
        {"crash_band": {"mixture": {"band_hz": [4000, 8000], "band_rms_dbfs": -30.0, "band_to_total_db": -6.0, "band_fraction": 0.25}}},
        {"crash_band": {"mixture": {"band_hz": [4000, 8000], "band_rms_dbfs": -20.0, "band_to_total_db": -4.0, "band_fraction": 0.5}}},
    ]
    result = _aggregate_crash_band(tracks, ("mixture",))
    assert result["mixture"]["band_rms_dbfs"] == -25.0
    assert result["mixture"]["band_to_total_db"] == -5.0
    assert result["mixture"]["band_fraction"] == 0.375
    assert result["mixture"]["band_hz"] == [4000, 8000]
