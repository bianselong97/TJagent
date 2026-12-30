"""Spatial road-network detour and cross-facility conflict engine (OSM GeoJSON)."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

DEFAULT_NEAR_KM = 1.2
KM_PER_DEGREE_LAT = 111.32
IGNORED_ROAD_NAMES = frozenset({"匝道"})


@dataclass(frozen=True)
class RoadEdge:
    """Directed road segment in local planar kilometer coordinates."""

    target: str
    length_km: float
    facility_id: str
    road_name: str
    p1: tuple[float, float]
    p2: tuple[float, float]


@dataclass(frozen=True)
class DetourInfo:
    """Shortest detour around a closed facility."""

    facility_id: str
    detour_km: float
    extra_km: float
    roads: tuple[str, ...]
    via_facilities: tuple[str, ...]
    river_crossings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "facility_id": self.facility_id,
            "detour_km": round(self.detour_km, 2),
            "extra_km": round(self.extra_km, 2),
            "roads": list(self.roads),
            "via_facilities": list(self.via_facilities),
            "river_crossings": list(self.river_crossings),
        }


@dataclass(frozen=True)
class PairRelation:
    """Spatial & traffic-diversion conflict analysis between two facilities."""

    facility_a: str
    facility_b: str
    distance_km: float
    is_near: bool
    detour_overlap: tuple[str, ...]
    shared_crossings: tuple[str, ...]
    conflict: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "facility_a": self.facility_a,
            "facility_b": self.facility_b,
            "distance_km": round(self.distance_km, 2),
            "is_near": self.is_near,
            "detour_overlap": list(self.detour_overlap),
            "shared_crossings": list(self.shared_crossings),
            "conflict": self.conflict,
        }


def _extract_polylines(geometry: dict[str, Any]) -> list[list[list[float]]]:
    gtype = geometry["type"]
    coords = geometry["coordinates"]
    if gtype == "Point":
        return [[coords]]
    if gtype == "LineString":
        return [coords]
    return coords


def _segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    """Return True if line segments AB and CD strictly intersect."""
    def orient(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> int:
        cross = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        if cross > 0:
            return 1
        if cross < 0:
            return -1
        return 0

    return orient(a, b, c) != orient(a, b, d) and orient(c, d, a) != orient(c, d, b)


def _crosses_polyline(
    p1: tuple[float, float],
    p2: tuple[float, float],
    polyline: list[tuple[float, float]],
) -> bool:
    return any(_segments_intersect(p1, p2, q1, q2) for q1, q2 in pairwise(polyline))


def _dijkstra(
    adjacency: dict[str, list[RoadEdge]],
    source: str,
    closed_facility: str | None = None,
) -> tuple[dict[str, float], dict[str, tuple[str, RoadEdge]]]:
    """Run Dijkstra shortest path optionally avoiding edges of `closed_facility`."""
    dist: dict[str, float] = {source: 0.0}
    prev: dict[str, tuple[str, RoadEdge]] = {}
    heap: list[tuple[float, str]] = [(0.0, source)]

    while heap:
        cur_d, u = heapq.heappop(heap)
        if cur_d > dist[u] + 1e-12:
            continue
        for edge in adjacency.get(u, ()):
            if closed_facility and edge.facility_id == closed_facility:
                continue
            cand = cur_d + edge.length_km
            if cand < dist.get(edge.target, math.inf) - 1e-9:
                dist[edge.target] = cand
                prev[edge.target] = (u, edge)
                heapq.heappush(heap, (cand, edge.target))
    return dist, prev


class SpatialConflictAnalyzer:
    """Computes road-network detours and same-night closure conflicts from OSM GeoJSON.

    Two facilities `A` and `B` cannot close on the same night if any of three criteria holds:
      1. Shortest road distance between endpoints is <= `near_km` (queue spillback risk).
      2. Closing one facility diverts traffic directly onto the other facility.
      3. Both facilities' detours cross the river via the same bridge/tunnel crossing.
    """

    def __init__(
        self,
        geojson: dict[str, Any],
        facility_ids: list[str],
        near_km: float = DEFAULT_NEAR_KM,
    ) -> None:
        self.facility_ids = list(facility_ids)
        self.near_km = near_km

        shapes = [
            (feat["properties"], _extract_polylines(feat["geometry"]))
            for feat in geojson["features"]
        ]
        # Reference point for equirectangular planar projection
        ref_lon, ref_lat = next(
            lines[0][0] for props, lines in shapes if props.get("kind") == "facility"
        )
        km_per_deg_lon = KM_PER_DEGREE_LAT * math.cos(math.radians(ref_lat))

        def project(pt: list[float]) -> tuple[float, float]:
            return (pt[0] - ref_lon) * km_per_deg_lon, (pt[1] - ref_lat) * KM_PER_DEGREE_LAT

        def node_key(pt: list[float]) -> str:
            return f"{pt[0]:.5f},{pt[1]:.5f}"

        adjacency: dict[str, list[RoadEdge]] = {}
        endpoints: dict[str, tuple[str, str]] = {}
        base_length: dict[str, float] = {}
        water_lines: list[list[tuple[float, float]]] = []

        target_set = set(self.facility_ids)
        for props, lines in shapes:
            kind = props.get("kind")
            if kind == "water":
                for line in lines:
                    water_lines.append([project(pt) for pt in line])
                continue
            if kind not in ("facility", "road"):
                continue

            fac_id = props.get("id", "") if kind == "facility" and props.get("id") in target_set else ""
            road_name = str(props.get("name", ""))
            for line in lines:
                for raw_a, raw_b in pairwise(line):
                    pa, pb = project(raw_a), project(raw_b)
                    seg_km = math.dist(pa, pb)
                    na, nb = node_key(raw_a), node_key(raw_b)
                    adjacency.setdefault(na, []).append(
                        RoadEdge(nb, seg_km, fac_id, road_name, pa, pb)
                    )
                    adjacency.setdefault(nb, []).append(
                        RoadEdge(na, seg_km, fac_id, road_name, pb, pa)
                    )
            if fac_id:
                main_line = lines[0]
                endpoints[fac_id] = (node_key(main_line[0]), node_key(main_line[-1]))
                base_length[fac_id] = sum(
                    math.dist(project(a), project(b)) for a, b in pairwise(main_line)
                )

        missing = [fid for fid in self.facility_ids if fid not in endpoints]
        if missing:
            raise ValueError(f"Facilities missing from region_map.json: {', '.join(missing)}")

        self.detours: dict[str, DetourInfo | None] = {
            fid: self._compute_detour(
                adjacency, fid, endpoints[fid][0], endpoints[fid][1], base_length[fid], water_lines
            )
            for fid in self.facility_ids
        }

        unblocked_dists = {
            fid: [_dijkstra(adjacency, ep)[0] for ep in endpoints[fid]]
            for fid in self.facility_ids
        }

        self.relations: dict[str, dict[str, PairRelation]] = {}
        for fa in self.facility_ids:
            self.relations[fa] = {}
            for fb in self.facility_ids:
                if fa == fb:
                    continue
                min_km = min(
                    dmap.get(ep_b, math.inf)
                    for dmap in unblocked_dists[fa]
                    for ep_b in endpoints[fb]
                )
                self.relations[fa][fb] = self._evaluate_pair(fa, fb, min_km)

    @staticmethod
    def _compute_detour(
        adjacency: dict[str, list[RoadEdge]],
        facility_id: str,
        start_node: str,
        end_node: str,
        base_km: float,
        water_lines: list[list[tuple[float, float]]],
    ) -> DetourInfo | None:
        dist, prev = _dijkstra(adjacency, start_node, closed_facility=facility_id)
        if end_node not in dist:
            return None

        path_edges: list[RoadEdge] = []
        cursor = end_node
        while cursor in prev:
            cursor, edge = prev[cursor]
            path_edges.append(edge)
        path_edges.reverse()

        roads: list[str] = []
        via_facs: list[str] = []
        crossings: list[str] = []
        for edge in path_edges:
            if edge.road_name and edge.road_name not in IGNORED_ROAD_NAMES:
                if not roads or roads[-1] != edge.road_name:
                    roads.append(edge.road_name)
            if edge.facility_id and edge.facility_id not in via_facs:
                via_facs.append(edge.facility_id)
            if any(_crosses_polyline(edge.p1, edge.p2, w) for w in water_lines):
                if edge.road_name and edge.road_name not in crossings:
                    crossings.append(edge.road_name)

        return DetourInfo(
            facility_id=facility_id,
            detour_km=dist[end_node],
            extra_km=max(0.0, dist[end_node] - base_km),
            roads=tuple(roads),
            via_facilities=tuple(sorted(via_facs)),
            river_crossings=tuple(crossings),
        )

    def _evaluate_pair(self, fa: str, fb: str, min_km: float) -> PairRelation:
        da, db = self.detours[fa], self.detours[fb]
        overlap: list[str] = []
        if da and fb in da.via_facilities:
            overlap.append(fa)
        if db and fa in db.via_facilities:
            overlap.append(fb)

        shared: list[str] = []
        if da and db and not overlap:
            shared = [c for c in da.river_crossings if c in db.river_crossings]

        is_near = min_km <= self.near_km
        conflict = is_near or bool(overlap) or bool(shared)
        return PairRelation(
            facility_a=fa,
            facility_b=fb,
            distance_km=min_km,
            is_near=is_near,
            detour_overlap=tuple(overlap),
            shared_crossings=tuple(shared),
            conflict=conflict,
        )

    def conflict_matrix(self) -> dict[str, tuple[str, ...]]:
        """Return mapping facility_id -> tuple of conflicting facility IDs."""
        return {
            fid: tuple(other for other, rel in row.items() if rel.conflict)
            for fid, row in self.relations.items()
        }

    def explain_pair(self, fa: str, fb: str, names: dict[str, str]) -> str:
        """Generate a human-readable Chinese explanation of the spatial relationship."""
        rel = self.relations[fa][fb]
        parts: list[str] = []
        if rel.is_near:
            parts.append(f"沿道路相距仅 {rel.distance_km:.1f} km（≤ {self.near_km:.1f} km）")
        for closed_f in rel.detour_overlap:
            other = fb if closed_f == fa else fa
            detour = self.detours[closed_f]
            extra_str = f"（多走 {detour.extra_km:.1f} km）" if detour else ""
            parts.append(f"{names.get(closed_f, closed_f)}封道后车流绕行{names.get(other, other)}{extra_str}")
        if rel.shared_crossings:
            parts.append(f"封道后均绕行{'、'.join(rel.shared_crossings)}")
        if not parts:
            return f"沿道路相距 {rel.distance_km:.1f} km，绕行路线互不重叠，可同夜施工"
        return "；".join(parts)

    def summary_report(self, names: dict[str, str]) -> dict[str, Any]:
        """Structured report of detours, pairwise relations, and conflict matrix."""
        pairs = []
        for idx, fa in enumerate(self.facility_ids):
            for fb in self.facility_ids[idx + 1 :]:
                rel = self.relations[fa][fb]
                entry = rel.to_dict()
                entry["explanation"] = self.explain_pair(fa, fb, names)
                pairs.append(entry)
        return {
            "near_km_threshold": self.near_km,
            "detours": {
                fid: (d.to_dict() if d is not None else None)
                for fid, d in self.detours.items()
            },
            "pairs": pairs,
            "conflicts": {k: list(v) for k, v in self.conflict_matrix().items()},
        }
