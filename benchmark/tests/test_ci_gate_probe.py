def test_ci_gate_probe():
    """Deliberately failing probe: verifies Benchmark QA blocks merging."""
    assert False, "disposable QA gate probe"
