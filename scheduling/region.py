"""Which facilities may not be closed on the same night, derived from shared/region_map.json.

Two facilities are in conflict when
  1. they are at most NEAR_KM apart along the roads, so that their queues meet,
  2. one of them is on the detour of the other, or
  3. both detours cross the river in the same place.
A detour is the shortest way between the two ends of a closed facility.

Usage (from the repository root):
    python -m scheduling.region            # prints the relations and checks shared/facilities.json
    python -m scheduling.region --write    # also updates "neighbors" in shared/facilities.json
"""

import argparse
import heapq
import json
import math
import sys
from itertools import pairwise

from scheduling import SHARED_DIR

NEAR_KM = 1.2
KM_PER_DEGREE = 111.32
RAMP = "匝道"


def lines_of(geometry: dict) -> list:
    c = geometry["coordinates"]
    return {"Point": [[c]], "LineString": [c]}.get(geometry["type"], c)


def ways(edges: dict, start: str, closed: str | None = None) -> tuple[dict, dict]:
    """Distances from a node along the roads, and the last edge on the way to each node."""
    far, back, heap = {start: 0.0}, {}, [(0.0, start)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > far[u]:
            continue
        for e in edges.get(u, ()):
            x = d + e["km"]
            if (closed and e["facility"] == closed) or x >= far.get(e["to"], math.inf) - 1e-9:
                continue
            far[e["to"]], back[e["to"]] = x, (u, e)
            heapq.heappush(heap, (x, e["to"]))
    return far, back


def crosses(a, b, line) -> bool:
    def side(p, q, r):
        v = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        return (v > 0) - (v < 0)
    return any(side(a, b, p) != side(a, b, q) and side(p, q, a) != side(p, q, b) for p, q in pairwise(line))


class Region:
    """detour[f]: {km, extra, roads, facilities, crossings} or None without another way
    pair[f][g]: {km, near, via, share, conflict}"""

    def __init__(self, data: dict, ids: list[str]):
        shapes = [(x["properties"], lines_of(x["geometry"])) for x in data["features"]]
        lon, lat = next(lines[0][0] for p, lines in shapes if p["kind"] == "facility")
        kx = KM_PER_DEGREE * math.cos(math.radians(lat))
        edges, ends, length = {}, {}, {}
        for p, lines in shapes:
            if p["kind"] not in ("facility", "road"):
                continue
            fac = p["id"] if p["kind"] == "facility" and p["id"] in ids else ""
            for line in lines:
                for a, b in pairwise(line):
                    xy = [((q[0] - lon) * kx, (q[1] - lat) * KM_PER_DEGREE) for q in (a, b)]
                    for i, j in ((0, 1), (1, 0)):        # roads are joined where they share a coordinate
                        edges.setdefault(self.node((a, b)[i]), []).append(
                            {"to": self.node((a, b)[j]), "km": math.dist(*xy), "facility": fac, "name": p.get("name", ""), "line": (xy[i], xy[j])})
            if fac:                                      # the first line runs from end to end, further ones are the other carriageway
                ends[fac] = [self.node(lines[0][0]), self.node(lines[0][-1])]
                length[fac] = sum(math.hypot((b[0] - a[0]) * kx, (b[1] - a[1]) * KM_PER_DEGREE) for a, b in pairwise(lines[0]))
        missing = [f for f in ids if f not in ends]
        if missing:
            raise ValueError(f"facilities not on the map: {', '.join(missing)}")
        water = [[((q[0] - lon) * kx, (q[1] - lat) * KM_PER_DEGREE) for q in line] for p, lines in shapes if p["kind"] == "water" for line in lines]

        self.detour = {f: self.way_round(edges, f, *ends[f], length[f], water) for f in ids}
        free = {f: [ways(edges, e)[0] for e in ends[f]] for f in ids}
        self.pair = {f: {g: self.relation(f, g, min(w.get(e, math.inf) for w in free[f] for e in ends[g])) for g in ids if g != f} for f in ids}

    @staticmethod
    def node(p) -> str:
        return f"{p[0]:.5f},{p[1]:.5f}"

    @staticmethod
    def way_round(edges, f, start, end, length, water) -> dict | None:
        far, back = ways(edges, start, f)
        if end not in far:
            return None
        path, at = [], end
        while at in back:
            at, e = back[at]
            path.insert(0, e)
        roads = []
        for e in path:
            if e["name"] and e["name"] != RAMP and (not roads or roads[-1] != e["name"]):
                roads.append(e["name"])
        return {"km": far[end], "extra": far[end] - length, "roads": roads, "facilities": {e["facility"] for e in path} - {""},
                "crossings": list(dict.fromkeys(e["name"] for e in path if any(crosses(*e["line"], w) for w in water)))}

    def relation(self, f, g, km) -> dict:
        a, b = self.detour[f], self.detour[g]
        via = [x for x, d, y in ((f, a, g), (g, b, f)) if d and y in d["facilities"]]
        share = [r for r in a["crossings"] if r in b["crossings"]] if a and b and not via else []
        return {"km": km, "near": km <= NEAR_KM, "via": via, "share": share, "conflict": km <= NEAR_KM or bool(via or share)}

    def conflicts(self) -> dict[str, list[str]]:
        return {f: [g for g, r in row.items() if r["conflict"]] for f, row in self.pair.items()}


def explain(r: dict, names: dict, f: str, g: str) -> str:
    why = [f"沿道路只相距 {r['km']:.1f} km"] if r["near"] else []
    why += [f"{names[x]}封道后车流绕行{names[g if x == f else f]}" for x in r["via"]]
    why += [f"封道后都绕行{'、'.join(r['share'])}"] if r["share"] else []
    return "；".join(why) or f"沿道路相距 {r['km']:.1f} km，绕行路线互不影响"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    file = SHARED_DIR / "facilities.json"
    facilities = json.loads(file.read_text(encoding="utf-8"))
    names, ids = {f["id"]: f["name"] for f in facilities}, [f["id"] for f in facilities]
    region = Region(json.loads((SHARED_DIR / "region_map.json").read_text(encoding="utf-8")), ids)
    for f in ids:
        d = region.detour[f]
        print(f"{f} {names[f]}：" + (f"绕行多走 {d['extra']:.1f} km，经过 {'、'.join(d['roads'])}" if d else "封道后没有绕行路线"))
    for i, f in enumerate(ids):
        for g in ids[i + 1:]:
            r = region.pair[f][g]
            print(f"{f}–{g} {'不能同夜' if r['conflict'] else '可以同夜'}：{explain(r, names, f, g)}")

    found = region.conflicts()
    wrong = [f for f in facilities if set(f["neighbors"]) != set(found[f["id"]])]
    if not wrong:
        print("facilities.json 的 neighbors 与地图一致")
        return 0
    for f in wrong:
        print(f"{f['id']}：neighbors 为 {f['neighbors']}，按地图应为 {found[f['id']]}")
        f["neighbors"] = found[f["id"]]
    if not args.write:
        return 1
    rows = [json.dumps(f, ensure_ascii=False, indent=2) for f in facilities]
    file.write_text("[\n" + ",\n".join(rows).replace("\n", "\n  ").replace("{", "  {", 1) + "\n]\n", encoding="utf-8", newline="\n")
    print("已更新 facilities.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
