"""The schedule with the lowest total cost, found by an exact search.

Night n is the evening of start + n. The work runs from 00:00 to 05:00 the next morning.
One night of work is a job. A night lowers the severity by at most STEP, so an order with a
severity of SERIOUS or more needs two jobs: W005, then W005-2.

Hard rules      no work above the rain limit or on a blocked night, at most `crew` jobs per night,
                no conflicting facilities on the same night, the second visit after the first
Cost of a job   delay + wait * severity * nights waited
                + 1000 * nights late * (0.5 + severity) after the 48 hours of a high-risk job
                + CHANGE when a job moves away from an existing schedule
                or SKIP when the job is left out
The page src/ui/web/index.html uses the same rules and costs for changes made in the chat.
"""

import math
from dataclasses import dataclass, field, replace
from datetime import date, timedelta

NIGHTS = 7
HIGH, MEDIUM = 0.7, 0.4
STEP, SERIOUS = 0.5, 0.7
DUE = 1                                    # last night within 48 hours
LATE, CHANGE = 1000, 3
SKIP = {"high": 1e5, "medium": 1e4, "low": 40}
WAIT = 0.6                                 # minutes of delay that one night of waiting is worth at severity 1


def level(severity: float) -> str:
    return "high" if severity >= HIGH else "medium" if severity >= MEDIUM else "low"


def round2(x: float) -> float:
    return math.floor(x * 100 + 0.5) / 100


@dataclass(frozen=True)
class Job:
    id: str
    order: str
    facility: str
    visit: int
    severity: float
    after: str | None = None               # id of the first visit

    @property
    def level(self) -> str:
        return level(self.severity)

    @property
    def left(self) -> float:
        """Severity expected after this night."""
        return round2(self.severity - STEP) if self.severity >= SERIOUS else 0.0

    @property
    def required(self) -> bool:
        return self.level != "low" or self.after is not None


@dataclass(frozen=True)
class Case:
    orders: list[dict]                     # shared/work_orders.json
    conflicts: dict[str, list[str]]        # facility -> facilities that may not close on the same night
    traffic: dict                          # shared/traffic.json
    start: date
    rain: list[float]                      # mm/h, the wettest hour of each night
    rain_limit: float = 2
    crew: int = 2
    blocks: frozenset = field(default_factory=frozenset)      # (facility, night)

    def change(self, **fields) -> "Case":
        return replace(self, **fields)

    def day(self, n: int) -> date:
        """The morning on which the work of night n is done."""
        return self.start + timedelta(days=n + 1)

    def jobs(self) -> list[Job]:
        out = []
        for o in self.orders:
            first = Job(o["order_id"], o["order_id"], o["facility_id"], 1, o["severity"])
            out.append(first)
            if first.left:
                out.append(Job(f"{first.id}-2", first.order, first.facility, 2, first.left, first.id))
        return out

    def is_open(self, job: Job, n: int) -> bool:
        return self.rain[n] <= self.rain_limit and (job.facility, n) not in self.blocks

    def delay(self, facility: str, n: int) -> float:
        """Extra minutes per vehicle, BPR function with the closed lanes taken out of the capacity."""
        t = self.traffic
        x = t["load"][facility] * t["weekday_factor"][self.day(n).weekday()]
        narrow = t["lanes"] / (t["lanes"] - t["lanes_closed"])
        return t["free_flow_min"] * t["alpha"] * ((narrow * x) ** t["beta"] - x ** t["beta"])

    def cost(self, job: Job, n: int | None, old: dict | None = None) -> float:
        if n is None:
            return SKIP["medium" if job.level == "low" and job.after else job.level]
        high = job.level == "high"
        cost = self.delay(job.facility, n) + (0 if high and n <= DUE else WAIT * job.severity * n)
        if high and n > DUE:
            cost += LATE * (n - DUE) * (0.5 + job.severity)
        if old and job.id in old and old[job.id] != n:
            cost += CHANGE
        return cost

    def total(self, plan: dict, old: dict | None = None) -> float:
        return sum(self.cost(j, plan[j.id], old) for j in self.jobs())


def prices(options: list, room: int) -> tuple[list[float], float]:
    """A price for each place of a night, raised while more jobs want the night than fit (Lagrangian relaxation).

    For any prices, the cheapest priced options minus the price of all places never exceed the real cost.
    """
    price, best, top, step = [0.0] * NIGHTS, -math.inf, [0.0] * NIGHTS, 400.0
    for _ in range(300):
        load, value = [0] * NIGHTS, -sum(price) * room
        for option in options:
            x, n = min(((c + (0 if n is None else price[n]), i) for i, (n, c) in enumerate(option)))
            value += x
            if (night := option[n][0]) is not None:
                load[night] += 1
        if value > best:
            best, top = value, price
        price = [max(0.0, p + step * (k - room)) for p, k in zip(price, load)]
        step *= 0.96
    return top, best


def solve(case: Case, old: dict | None = None) -> dict[str, int | None]:
    """Night of each job, or None for a job left out. Branch and bound with memory of the states reached."""
    jobs = sorted(case.jobs(), key=lambda j: -j.severity)      # a second visit always follows its first one here
    options = [sorted([(n, case.cost(j, n, old)) for n in range(NIGHTS) if case.is_open(j, n)] + [(None, case.cost(j, None))],
                      key=lambda x: x[1]) for j in jobs]
    price, _ = prices(options, case.crew)
    rest = [0.0]
    for option in reversed(options):
        rest.insert(0, rest[0] + min(c + (0 if n is None else price[n]) for n, c in option))

    # The jobs left depend only on how full each night is, on the kinds of facility closed and on the first
    # visits they wait for. Facilities with the same conflicts are of one kind.
    kinds = {f: tuple(sorted(g)) for f, g in case.conflicts.items()}
    waits = [[p.id for p in jobs[:i] if any(q.after == p.id for q in jobs[i:])] for i in range(len(jobs))]
    seen = [{} for _ in jobs]
    nights = [[] for _ in range(NIGHTS)]
    current, best = {}, [math.inf, None]

    def go(i: int, cost: float, free: float) -> None:
        """free: price of the places still free"""
        if cost + rest[i] - free >= best[0] - 1e-9:
            return
        if i == len(jobs):
            if cost < best[0]:             # places left over make the bound lower than the cost
                best[:] = cost, dict(current)
            return
        key = (tuple(None if len(x) >= case.crew else (len(x), frozenset(kinds[f] for f in x)) for x in nights),
               tuple(current[p] for p in waits[i]))
        if seen[i].get(key, math.inf) <= cost + 1e-9:
            return
        seen[i][key] = cost
        job = jobs[i]
        for n, extra in options[i]:
            if n is None:
                current[job.id] = None
                go(i + 1, cost + extra, free)
                continue
            if job.after and (current[job.after] is None or current[job.after] >= n):
                continue
            if len(nights[n]) >= case.crew or any(f in case.conflicts[job.facility] for f in nights[n]):
                continue
            current[job.id] = n
            nights[n].append(job.facility)
            go(i + 1, cost + extra, free - price[n])
            nights[n].pop()

    go(0, 0.0, sum(price) * case.crew)
    return {j.id: best[1][j.id] for j in case.jobs()}


def overdue(case: Case, plan: dict) -> list[Job]:
    """Jobs that miss their limit: high risk within 48 hours, medium risk and second visits within the week."""
    return [j for j in case.jobs() if (j.required if plan[j.id] is None else j.level == "high" and plan[j.id] > DUE)]
