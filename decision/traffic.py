"""BPR traffic delay estimation model for lane closures."""

from __future__ import annotations

from datetime import date
from typing import Any

from decision.models import TrafficConfig


class TrafficDelayModel:
    """Estimates per-vehicle delay induced by closing maintenance lanes.

    Uses the standard Bureau of Public Roads (BPR) link performance function:
        t(V) = t0 * [1 + alpha * (V / C)^beta]

    When `m` out of `n` lanes are closed, effective capacity shrinks by `(n - m) / n`,
    so the volume-to-capacity ratio increases from `x` to `x * n / (n - m)`.
    The incremental delay per vehicle is:
        delta_t = t0 * alpha * [((n / (n - m)) * x)^beta - x^beta]
    """

    def __init__(self, config: TrafficConfig) -> None:
        if config.lanes <= 0:
            raise ValueError(f"lanes must be positive, got {config.lanes}")
        if not (0 < config.lanes_closed < config.lanes):
            raise ValueError(
                f"lanes_closed ({config.lanes_closed}) must be in (0, lanes={config.lanes})"
            )
        if len(config.weekday_factor) != 7:
            raise ValueError("weekday_factor must have 7 entries (Monday..Sunday)")
        self.config = config

    def base_vc_ratio(self, facility_id: str, work_day: date) -> float:
        """Return baseline V/C ratio `x` on the given work morning (00:00–05:00)."""
        if facility_id not in self.config.load:
            raise KeyError(f"Traffic load not configured for facility '{facility_id}'")
        load = self.config.load[facility_id]
        factor = self.config.weekday_factor[work_day.weekday()]
        return load * factor

    def travel_time_open(self, facility_id: str, work_day: date) -> float:
        """Normal travel time in minutes without lane closure."""
        x = self.base_vc_ratio(facility_id, work_day)
        c = self.config
        return c.free_flow_min * (1.0 + c.alpha * (x**c.beta))

    def travel_time_closed(
        self, facility_id: str, work_day: date, lanes_closed: int | None = None
    ) -> float:
        """Travel time in minutes when maintenance lanes are closed."""
        c = self.config
        closed = c.lanes_closed if lanes_closed is None else lanes_closed
        if not (0 < closed < c.lanes):
            raise ValueError(f"Invalid lanes_closed={closed} for total lanes={c.lanes}")
        x = self.base_vc_ratio(facility_id, work_day)
        narrow_ratio = c.lanes / (c.lanes - closed)
        return c.free_flow_min * (1.0 + c.alpha * ((narrow_ratio * x) ** c.beta))

    def extra_delay_min(
        self, facility_id: str, work_day: date, lanes_closed: int | None = None
    ) -> float:
        """Additional travel time per vehicle in minutes due to lane closure."""
        c = self.config
        closed = c.lanes_closed if lanes_closed is None else lanes_closed
        if not (0 < closed < c.lanes):
            raise ValueError(f"Invalid lanes_closed={closed} for total lanes={c.lanes}")
        x = self.base_vc_ratio(facility_id, work_day)
        narrow_ratio = c.lanes / (c.lanes - closed)
        return c.free_flow_min * c.alpha * (((narrow_ratio * x) ** c.beta) - (x**c.beta))

    def delay_breakdown(self, facility_id: str, work_day: date) -> dict[str, Any]:
        """Detailed traffic impact breakdown for explainability and reporting."""
        x = self.base_vc_ratio(facility_id, work_day)
        narrow = self.config.lanes / (self.config.lanes - self.config.lanes_closed)
        t_open = self.travel_time_open(facility_id, work_day)
        t_closed = self.travel_time_closed(facility_id, work_day)
        return {
            "facility_id": facility_id,
            "work_day": work_day.isoformat(),
            "weekday_factor": self.config.weekday_factor[work_day.weekday()],
            "vc_ratio_open": round(x, 4),
            "vc_ratio_closed": round(x * narrow, 4),
            "travel_time_open_min": round(t_open, 2),
            "travel_time_closed_min": round(t_closed, 2),
            "extra_delay_min": round(t_closed - t_open, 2),
        }
