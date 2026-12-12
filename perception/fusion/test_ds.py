"""Property checks for the Dempster-Shafer implementation.

Usage (from the repository root):
    python -m perception.fusion.test_ds
"""

import itertools
import random

from perception.fusion.ds import Mass, combine, combine_all


def close(x: float, y: float) -> bool:
    return abs(x - y) < 1e-9


def same(p: Mass, q: Mass) -> bool:
    return close(p.a, q.a) and close(p.n, q.n) and close(p.theta, q.theta)


def random_masses(n: int, seed: int = 0) -> list[Mass]:
    rnd = random.Random(seed)
    return [Mass.from_score(rnd.random(), rnd.random()) for _ in range(n)]


def test_masses_sum_to_one():
    assert all(close(m.a + m.n + m.theta, 1.0) for m in random_masses(50))


def test_order_independent():
    ms = random_masses(12)
    for p, q, r in itertools.combinations(ms, 3):
        assert same(combine(p, q)[0], combine(q, p)[0])
        assert same(combine_all([p, q, r])[0], combine_all([r, p, q])[0])


def test_vacuous_evidence_is_neutral():
    vacuous = Mass.from_score(0.9, 0.0)
    assert all(same(combine(m, vacuous)[0], m) for m in random_masses(50))


def test_agreement_without_conflict():
    combined, k = combine(Mass.from_score(1.0, 0.7), Mass.from_score(1.0, 0.8))
    assert close(k, 0.0) and close(combined.a, 1.0 - 0.3 * 0.2)


def test_combined_is_normalised():
    for p, q in itertools.combinations(random_masses(20), 2):
        c, k = combine(p, q)
        assert close(c.a + c.n + c.theta, 1.0) and 0.0 <= k < 1.0


def test_known_conflict_case():
    # W004-style case: visual says normal, vibration says abnormal
    c, k = combine(Mass.from_score(0.20, 0.7), Mass.from_score(0.93, 0.8))
    assert round(k, 3) == 0.424 and round(c.pignistic, 2) == 0.67


def test_change_only_source_gives_no_normal_mass():
    m = Mass.from_score(0.36, 0.9, supports_normal=False)
    assert close(m.n, 0.0) and close(m.a, 0.324) and close(m.a + m.n + m.theta, 1.0)
    # combined with a confident "abnormal" source there is no conflict
    _, k = combine(Mass.from_score(1.0, 0.8), m)
    assert close(k, 0.0)


def test_class_dependent_reliability():
    m = Mass.from_score(0.1, 0.9, reliability_normal=0.5)
    assert close(m.a, 0.09) and close(m.n, 0.45) and close(m.theta, 0.46)
    # equal reliabilities reproduce the symmetric assignment
    assert same(Mass.from_score(0.3, 0.7, reliability_normal=0.7), Mass.from_score(0.3, 0.7))


def test_total_conflict_raises():
    try:
        combine(Mass.from_score(1.0, 1.0), Mass.from_score(0.0, 1.0))
    except ValueError:
        return
    raise AssertionError("total conflict should raise")


def test_invalid_input_raises():
    try:
        Mass.from_score(1.2, 0.5)
    except ValueError:
        return
    raise AssertionError("score outside [0, 1] should raise")


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} tests passed")
