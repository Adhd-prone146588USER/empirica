from empirica.benchmark import make_benchmark


def test_benchmark_is_reproducible():
    a = make_benchmark(rows=2_000, seed=13)
    b = make_benchmark(rows=2_000, seed=13)
    assert a.train.equals(b.train)
    assert a.investigation.equals(b.investigation)
    assert a.ground_truth == b.ground_truth


def test_ground_truth_is_not_in_investigator_frames():
    benchmark = make_benchmark(rows=2_000, seed=13)
    assert "true_target" not in benchmark.train.columns
    assert "corrupted" not in benchmark.investigation.columns
    assert "affected" not in benchmark.final_test.columns
