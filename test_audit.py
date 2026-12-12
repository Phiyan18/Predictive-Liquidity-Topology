"""Automated test of audit_data.py: scenario days with known answers.   python test_audit.py"""
from __future__ import annotations
import shutil
from pathlib import Path
import numpy as np
import polars as pl
import config as C
import common as U
import synthetic as S

ROOT = Path("/tmp/_t_audit")
shutil.rmtree(ROOT, ignore_errors=True)
C.DATA_ROOT, C.WORK, C.REPORTS = ROOT / "Data", ROOT / "work", ROOT / "reports"
import process_day as PD, audit_data as A

F = "binance_futures/BTCUSDT"
DAY_MS = 120_000


def build():
    S.make_raw_day(C.DATA_ROOT, F, "2026-10-12", seed=1, duration_ms=DAY_MS, snap_every_ms=60_000)                       # normal
    S.make_raw_day(C.DATA_ROOT, F, "2026-10-13", seed=2, duration_ms=DAY_MS, snap_every_ms=30_000)                       # 3 gaps
    p = C.DATA_ROOT / F / "orderbook" / "2026-10-13.parquet"; df = pl.read_parquet(p); d0 = U.day_start_ms("2026-10-13")
    for t in (20_000, 50_000, 80_000):
        v = df.filter((pl.col("event_type") == "update") & (pl.col("event_time") >= d0 + t))["final_update_id"].min()
        df = df.filter(~((pl.col("event_type") == "update") & (pl.col("final_update_id") == v)))
    df.write_parquet(p, row_group_size=5000)
    S.make_raw_day(C.DATA_ROOT, F, "2026-10-14", seed=3, duration_ms=DAY_MS, snap_every_ms=60_000)                       # no snapshot
    p = C.DATA_ROOT / F / "orderbook" / "2026-10-14.parquet"; pl.read_parquet(p).filter(pl.col("event_type") != "snapshot").write_parquet(p, row_group_size=5000)
    cfg = PD.Cfg(tick=0.1, day_ms=DAY_MS)
    man = {}
    for d in ("2026-10-12", "2026-10-13"):
        man[d] = PD.process_day(C.raw_path("fut", "orderbook", d), C.raw_path("fut", "trades", d), C.work_dir("fut", "panel") / f"{d}.parquet", d, cfg)
    return man


def main():
    man = build()
    ins = C.INSTRUMENTS["fut"]
    res = {}
    for d in ("2026-10-12", "2026-10-13", "2026-10-14"):
        r = A.audit_day(("fut", d, 3, ins.chain_mode, ins.tick, str(C.raw_path("fut", "orderbook", d)), str(C.raw_path("fut", "trades", d)), DAY_MS))
        assert r["error"] is None, r["error"]
        res[d] = (r, A.day_issues("fut", d, r, man.get(d), ins, DAY_MS))
    # late first snapshot: drop the initial snapshot of day 2026-10-12's twin so the only snapshot arrives 60 s into the (120 s) day
    S.make_raw_day(C.DATA_ROOT, F, "2026-10-16", seed=5, duration_ms=DAY_MS, snap_every_ms=60_000)
    p = C.DATA_ROOT / F / "orderbook" / "2026-10-16.parquet"; df = pl.read_parquet(p)
    s_ids = sorted(df.filter(pl.col("event_type") == "snapshot")["last_update_id"].unique().to_list())
    pl.concat([df.filter((pl.col("event_type") == "update") & (pl.col("final_update_id") <= s_ids[1])), df.filter((pl.col("event_type") == "snapshot") & (pl.col("last_update_id") == s_ids[1])),
               df.filter((pl.col("event_type") == "update") & (pl.col("final_update_id") > s_ids[1]))]).write_parquet(p, row_group_size=5000)
    r = A.audit_day(("fut", "2026-10-16", 3, ins.chain_mode, ins.tick, str(C.raw_path("fut", "orderbook", "2026-10-16")), str(C.raw_path("fut", "trades", "2026-10-16")), DAY_MS))
    li = {i.code: i for i in A.day_issues("fut", "2026-10-16", r, None, ins, DAY_MS)}
    assert "LATE_FIRST_SNAPSHOT" in li and "unknown for the first" in li["LATE_FIRST_SNAPSHOT"].message, list(li)
    assert abs(r["book"]["predicted_valid_frac"] - 0.5) < 0.02, r["book"]["predicted_valid_frac"]
    print("PASS audit: late first snapshot is named (LATE_FIRST_SNAPSHOT) with the hours the book is unknown; predicted usable share 50%")
    codes = {d: {i.code for i in v[1]} for d, v in res.items()}
    sev = {d: {i.severity for i in v[1]} for d, v in res.items()}
    assert "ERROR" not in sev["2026-10-12"], codes["2026-10-12"]
    b = res["2026-10-13"][0]["book"]
    assert len(b["gaps"]) == 3 and "GAPS" in codes["2026-10-13"], b["gaps"]
    assert all(g["repair_t"] is not None and 9 < g["invalid_s"] < 11 for g in b["gaps"])
    assert all(g["repair_delay_s"] == max(0, g["repair_t"] - g["t"]) / 1000 for g in b["gaps"])
    # A ten-minute interruption can be a feed outage or a wait for a snapshot.
    for delay in (0, 600):
        gaps = [dict(g, invalid_s=600, repair_delay_s=delay) for g in b["gaps"]]
        outcome = dict(error=None, book=dict(b, gaps=gaps))
        findings = A.day_issues("fut", "2026-10-13", outcome, None, ins, DAY_MS)
        assert any(i.code == "SLOW_REPAIR" for i in findings) == (delay == 600)
    assert abs(b["predicted_valid_frac"] - man["2026-10-13"]["valid_frac"]) < 0.01, (b["predicted_valid_frac"], man["2026-10-13"]["valid_frac"])
    assert {"NO_SNAPSHOT", "LOW_VALID"} <= codes["2026-10-14"] and "ERROR" in sev["2026-10-14"]
    print("PASS audit: clean day has no errors; gap day -> 3 gaps with repair delays, predicted valid == pipeline valid (%.3f); snapshot-less day -> NO_SNAPSHOT + LOW_VALID" % b["predicted_valid_frac"])
    ins_ = lambda strict, tol, age=None: dict(matrix=[dict(tol_ms=t, margin_usd=m, inside=(strict if (t, m) == (0, 0.0) else tol if t >= 200 else strict), n=1000) for t in (0, 100, 200, 500, 1000) for m in (0.0, 1.0, 5.0)],
                                              breakdown=dict(median_distance_bps=1.0, outside_by_age=age or {"0-5s": (0.02, 100), "5-30s": (0.02, 100), "30-300s": (0.02, 100), "300-infs": (0.02, 100)}))
    f = lambda tm: {(i.severity, i.code) for i in A.day_issues("fut", "2026-10-12", {"error": None, "timing": tm}, None, ins, 86_400_000)}
    assert ("INFO", "TRADES_TIMING_SKEW") in f(ins_(0.90, 0.99)) and ("ERROR", "TRADES_OUTSIDE_BOOK") in f(ins_(0.78, 0.80)) and ("WARN", "TRADES_OUTSIDE_BOOK") in f(ins_(0.85, 0.90))
    assert ("WARN", "TRADES_STALE_AFTER_REPAIR") in f(ins_(0.96, 0.97, {"0-5s": (0.6, 200), "5-30s": (0.05, 500), "30-300s": (0.02, 5000), "300-infs": (0.01, 9000)}))
    print("PASS audit: trade-vs-book decision rules (timing skew vs wrong book vs stale after re-anchor)")


def test_gates_against_the_real_log():
    """Manifest lines shaped like the user's real quality log must give sensible verdicts under config.GATES."""
    import json, health
    mp = C.work_dir("fut", "panel") / "manifest.jsonl"
    base = dict(status="ok", n_gaps=40, invalid_sec=1000.0, crossed=0, snaps_bad=0, snaps_checked=8, snap_mismatch_median=0.0, n_rows=1, n_trades=1, seconds=1.0)
    cases = {  # day: (overrides, expected verdict)
        "2026-07-06": (dict(trade_in_book=0.892, valid_frac=0.42), "WARN"),        # uniform ~90% trades-in-book + partial day -> keep, flagged
        "2026-07-07": (dict(trade_in_book=0.945, valid_frac=0.07), "FAIL"),        # almost no usable time
        "2026-07-08": (dict(trade_in_book=0.93, valid_frac=0.95), "WARN"),
        "2026-07-09": (dict(trade_in_book=0.889, valid_frac=0.9, crossed=39, snaps_bad=8, snaps_checked=8), "FAIL"),   # snapshots disagree: genuinely bad
        "2026-07-10": (dict(trade_in_book=0.894, valid_frac=0.95, crossed=1), "WARN"),   # ONE crossed step must not fail a day
        "2026-07-11": (dict(trade_in_book=0.80, valid_frac=0.95), "FAIL"),
        "2026-07-12": (dict(trade_in_book=0.97, valid_frac=0.97), "PASS"),
        "2026-07-13": (dict(trade_in_book=0.80, trade_in_book_tol=0.99, valid_frac=0.97), "PASS"),   # strict low but tolerant fine -> tolerant metric decides
    }
    with open(mp, "w") as f:
        for d, (o, _) in cases.items():
            f.write(json.dumps({**base, "date": d, **o}) + "\n")
    dq = health.day_quality("fut").filter(pl.col("day").is_in(list(cases)))
    got = dict(zip(dq["day"].to_list(), dq["verdict"].to_list()))
    for d, (_, exp) in cases.items():
        assert got[d] == exp, (d, got[d], exp, dq.filter(pl.col("day") == d).row(0, named=True).get("reason"))
    print("PASS quality gates on log-shaped data: uniform ~90% trades-in-book -> WARN, 7% usable -> FAIL, 8/8 snapshot mismatch -> FAIL, one crossed step -> WARN, tolerant metric decides")


if __name__ == "__main__":
    main()
    test_gates_against_the_real_log()
    print("ALL AUDIT TESTS PASSED")
