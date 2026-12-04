#!/usr/bin/env python3
"""Score probabilistic forecasts stored as JSONL.

Usage:
    python scripts/score_forecasts.py forecasts.jsonl [--since YYYY-MM-DD] [--json]

Each line: {"id": ..., "made_at": ISO8601, "due": ISO8601, "prob": 0-1, "outcome": 0|1|null}
Lines with outcome null are pending and excluded from scores.
"""
import argparse
import json
import sys
from datetime import datetime, timezone

BUCKETS = [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.0001)]


def parse_time(value):
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def load(path, since):
    rows, warnings, seen = [], [], {}
    now = datetime.now(timezone.utc)
    with open(path, encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                warnings.append(f"line {n}: invalid JSON ({e.msg})")
                continue
            prob = row.get("prob")
            if not isinstance(prob, (int, float)) or not 0 <= prob <= 1:
                warnings.append(f"line {n}: prob must be 0-1, got {prob!r}")
                continue
            if row.get("outcome") not in (0, 1, None):
                warnings.append(f"line {n}: outcome must be 0, 1 or null")
                continue
            rid = row.get("id")
            if rid in seen:
                warnings.append(f"line {n}: duplicate id {rid!r} (first at line {seen[rid]}); later line ignored")
                continue
            seen[rid] = n
            due = parse_time(row.get("due"))
            if row.get("outcome") is not None and due and due > now:
                warnings.append(f"line {n}: outcome filled before due {row['due']}")
            if since and str(row.get("made_at", ""))[:10] < since:
                continue
            rows.append(row)
    return rows, warnings


def score(rows):
    done = [r for r in rows if r.get("outcome") is not None]
    result = {"total": len(rows), "scored": len(done), "pending": len(rows) - len(done)}
    if not done:
        return result
    brier = sum((r["prob"] - r["outcome"]) ** 2 for r in done) / len(done)
    directional = [r for r in done if r["prob"] != 0.5]
    hits = sum((r["prob"] > 0.5) == (r["outcome"] == 1) for r in directional)
    folded = [
        (r["prob"], r["outcome"]) if r["prob"] >= 0.5 else (1 - r["prob"], 1 - r["outcome"])
        for r in done
    ]
    calib = []
    for lo, hi in BUCKETS:
        grp = [(p, o) for p, o in folded if lo <= p < hi]
        if grp:
            calib.append({
                "range": f"{lo:.1f}-{min(hi, 1.0):.1f}",
                "n": len(grp),
                "avg_prob": round(sum(p for p, _ in grp) / len(grp), 3),
                "freq": round(sum(o for _, o in grp) / len(grp), 3),
            })
    result.update({
        "brier": round(brier, 4),
        "brier_always_0.5": 0.25,
        "hit_rate": round(hits / len(directional), 3) if directional else None,
        "directional_n": len(directional),
        "calibration": calib,
        "small_sample": len(done) < 20,
    })
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--since", help="only forecasts made on/after YYYY-MM-DD")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    try:
        rows, warnings = load(args.path, args.since)
    except FileNotFoundError:
        sys.exit(f"file not found: {args.path}")
    for w in warnings:
        print(f"WARN {w}", file=sys.stderr)
    res = score(rows)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return
    print(f"预测总数 {res['total']}，已判定 {res['scored']}，待判定 {res['pending']}")
    if not res["scored"]:
        return
    print(f"Brier {res['brier']}（每次说 0.5 = 0.25，低于它才说明判断有信息量）")
    if res["hit_rate"] is not None:
        print(f"方向命中率 {res['hit_rate']:.1%}（{res['directional_n']} 条非 0.5 预测）")
    print("校准（低于 0.5 的已翻成互补事件）：概率区间 | 条数 | 平均预测 | 实际频率")
    for c in res["calibration"]:
        print(f"  {c['range']} | {c['n']} | {c['avg_prob']} | {c['freq']}")
    if res["small_sample"]:
        print("样本少于 20 条：只报告，不据此修改规则。")


if __name__ == "__main__":
    main()
