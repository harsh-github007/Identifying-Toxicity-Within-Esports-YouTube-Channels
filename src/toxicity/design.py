"""Audit the annotation design without loading a text model or contacting a service."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

YES = {"1", "1.0", "yes", "y", "true", "toxic", "t"}
NO = {"0", "0.0", "no", "n", "false", "not toxic", "f", "clean"}


def allocate(capacities, n, flagged_share):
    """Allocate n draws across channels. Cover every nonempty stratum."""
    if not isinstance(n, int) or n < 1 or not 0 <= flagged_share <= 1:
        raise ValueError("Check sample size and flagged share")
    if any(not isinstance(count, int) or count < 0
           for pair in capacities.values() for count in pair):
        raise ValueError("Capacities must be nonnegative integers")
    total = {channel: sum(pair) for channel, pair in capacities.items()}
    draws = {channel: int(f > 0) + int(u > 0) for channel, (f, u) in capacities.items()}
    minimum = sum(draws.values())
    if not minimum <= n <= sum(total.values()):
        raise ValueError("Size must cover all populated strata and fit the sampling frame")
    for _ in range(n - minimum):
        channel = min((c for c in draws if draws[c] < total[c]), key=lambda c: (draws[c], c))
        draws[channel] += 1
    allocation = {}
    for channel, size in draws.items():
        flagged, other = capacities[channel]
        lo = max(int(flagged > 0), size - other)
        hi = min(flagged, size - int(other > 0))
        count = min(hi, max(lo, round(size * flagged_share)))
        allocation[channel] = (count, size - count)
    return allocation


def audit(key, labels):
    """Return completion bounds and weights adjusted for within-stratum response."""
    rows = {}
    comments = set()
    strata = defaultdict(list)
    for row in key:
        sid, cid = row["sample_id"], row["comment_id"]
        if any(not isinstance(x, str) or not x.strip()
               for x in (sid, cid, row["channel"], row["stratum"])):
            raise ValueError("Incomplete key")
        if sid in rows or cid in comments:
            raise ValueError("Duplicate sample or comment ID")
        weight = float(row["weight"])
        if not math.isfinite(weight) or weight < 1:
            raise ValueError("Invalid design weight")
        comments.add(cid)
        rows[sid] = weight
        strata[row["stratum"]].append((sid, row["channel"]))
    if not rows:
        raise ValueError("The sampling key is empty")
    seen, answers = set(), {}
    for row in labels:
        sid = row["sample_id"]
        if sid not in rows or sid in seen:
            raise ValueError("Unknown or duplicate sample ID in labels")
        seen.add(sid)
        answer = row["toxic"].strip().lower()
        if answer:
            if answer not in YES | NO:
                raise ValueError("Unknown binary label")
            answers[sid] = int(answer in YES)
    weights = {}
    missing_strata = 0
    for group in strata.values():
        base = rows[group[0][0]]
        if len({channel for _, channel in group}) != 1 or any(
                not math.isclose(rows[sid], base) for sid, _ in group):
            raise ValueError("Inconsistent stratum channel or weight")
        if not math.isclose(base * len(group), round(base * len(group))):
            raise ValueError("Stratum weights imply a fractional population")
        answered = [sid for sid, _ in group if sid in answers]
        if answered:
            weights.update({sid: base * len(group) / len(answered) for sid in answered})
        else:
            missing_strata += 1
    population = math.fsum(rows.values())
    positive = math.fsum(rows[sid] for sid in answers if answers[sid])
    negative = math.fsum(rows[sid] for sid in answers if not answers[sid])
    summary = dict(draws=len(rows), labelled=len(answers), unanswered=len(rows) - len(answers),
                   toxic=sum(answers.values()), population=round(population),
                   strata=len(strata), unanswered_strata=missing_strata,
                   completion_low=positive / population,
                   completion_high=(population - negative) / population)
    return summary, None if missing_strata else weights


if __name__ == "__main__":
    directory = Path(__file__).resolve().parents[2] / "data" / "annotation"
    with (directory / "sample_key.csv").open(encoding="utf-8-sig", newline="") as key, \
            (directory / "labels.csv").open(encoding="utf-8-sig", newline="") as labels:
        summary, _ = audit(csv.DictReader(key), csv.DictReader(labels))
    print(json.dumps(summary, indent=2))
