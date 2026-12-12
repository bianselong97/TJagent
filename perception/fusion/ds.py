"""Dempster-Shafer evidence theory on the binary frame {A: abnormal, N: normal}.

Each modality score s in [0, 1] (strength of evidence for "abnormal") is turned
into a basic probability assignment discounted by the modality reliability r:

    m({A}) = r * s,   m({N}) = r * (1 - s),   m(Theta) = 1 - r

When a source has already established that the state changed and its score only
grades how large the change is (vibration with a significant frequency shift),
the remainder is not evidence for "normal". Such a source is built with
supports_normal=False:

    m({A}) = r * s,   m({N}) = 0,           m(Theta) = 1 - r * s

Class-dependent discounting: a source can be more trustworthy when it says
"abnormal" than when it says "normal" (e.g. a crack detector with high
precision but modest recall). With separate reliabilities r_A and r_N:

    m({A}) = r_A * s,   m({N}) = r_N * (1 - s),   m(Theta) = 1 - m({A}) - m({N})

Masses are combined with Dempster's rule; the conflict K is the mass that the
sources assign to contradictory hypotheses (A in one, N in the other).
"""

from dataclasses import dataclass
from functools import reduce


@dataclass(frozen=True)
class Mass:
    """Basic probability assignment on {A}, {N} and Theta = {A, N}."""

    a: float
    n: float
    theta: float

    @staticmethod
    def from_score(score: float, reliability: float, supports_normal: bool = True,
                   reliability_normal: float | None = None) -> "Mass":
        """reliability applies to the "abnormal" part; reliability_normal (default:
        the same value) to the "normal" part."""
        r_n = reliability if reliability_normal is None else reliability_normal
        if not 0.0 <= score <= 1.0 or not 0.0 <= reliability <= 1.0 or not 0.0 <= r_n <= 1.0:
            raise ValueError(f"score and reliabilities must be in [0, 1], got {score}, {reliability}, {r_n}")
        a = reliability * score
        n = r_n * (1.0 - score) if supports_normal else 0.0
        return Mass(a=a, n=n, theta=1.0 - a - n)

    @property
    def belief(self) -> float:
        """Bel(A): mass committed exactly to abnormal."""
        return self.a

    @property
    def plausibility(self) -> float:
        """Pl(A): mass not contradicting abnormal."""
        return self.a + self.theta

    @property
    def pignistic(self) -> float:
        """BetP(A): probability of abnormal after splitting Theta evenly."""
        return self.a + self.theta / 2.0


def conflict(m1: Mass, m2: Mass) -> float:
    return m1.a * m2.n + m1.n * m2.a


def combine(m1: Mass, m2: Mass) -> tuple[Mass, float]:
    """Dempster's rule for two sources. Returns the combined mass and the conflict K."""
    k = conflict(m1, m2)
    if k >= 1.0 - 1e-12:
        raise ValueError("Total conflict: sources cannot be combined with Dempster's rule")
    norm = 1.0 - k
    a = (m1.a * m2.a + m1.a * m2.theta + m1.theta * m2.a) / norm
    n = (m1.n * m2.n + m1.n * m2.theta + m1.theta * m2.n) / norm
    theta = (m1.theta * m2.theta) / norm
    return Mass(a, n, theta), k


def combine_all(masses: list[Mass]) -> tuple[Mass, float]:
    """Combine any number of sources.

    Returns the combined mass and the overall conflict, computed from the
    product of the per-step normalisation factors: K = 1 - prod(1 - K_i).
    """
    if not masses:
        raise ValueError("No evidence to combine")

    def step(acc, m):
        mass, keep = acc
        combined, k = combine(mass, m)
        return combined, keep * (1.0 - k)

    result, keep = reduce(step, masses[1:], (masses[0], 1.0))
    return result, 1.0 - keep
