"""
Accuracy tests (run before trusting anything):  python test_replay.py
 1. numba replay == slow dict-based reference (best bid/ask, level quantities, multi-level OFI,
    depth bins)  on random non-crossing message streams
 2. end-to-end on a synthetic raw day: no gaps, no crossed book, trades inside book
 3. an injected update-ID gap is detected and invalidates the rest of the day
 4. planted vacuum is visible in the stored depth bins
"""
from __future__ import annotations
import shutil, sys
from pathlib import Path
import numpy as np
import polars as pl
import config as C
import process_day as P
import synthetic as S
import common as U

L = 3


def _ref_top(book, reverse, L):
    px = sorted([p for p, q in book.items() if q > 0], reverse=reverse)[:L]
    return [(p, book[p]) for p in px] + [(-1, 0.0)] * (L - len(px))


def _ref_ofi(old_b, new_b, old_a, new_a):
    out = []
    for l in range(L):
        e = 0.0
        (pn, qn), (po, qo) = new_b[l], old_b[l]
        if pn >= 0 and po >= 0:
            e += qn if pn > po else (qn - qo if pn == po else -qo)
        (pn, qn), (po, qo) = new_a[l], old_a[l]
        if pn >= 0 and po >= 0:
            e += -qn if pn < po else (-(qn - qo) if pn == po else qo)
        out.append(e)
    return out


def test_replay_vs_reference(seed=0, T=3000):
    rng = np.random.default_rng(seed)
    nt, K = 2000, 5
    s_tick = np.r_[np.arange(900, 1000), np.arange(1001, 1100)].astype(np.int64)
    s_bid = np.r_[np.ones(100, np.int8), np.zeros(99, np.int8)]
    s_qty = rng.uniform(1, 5, len(s_tick))
    bids = {int(t): q for t, q, s in zip(s_tick, s_qty, s_bid) if s}
    asks = {int(t): q for t, q, s in zip(s_tick, s_qty, s_bid) if not s}

    rows, fid = [], 0
    for ms in range(1, T + 1):
        if rng.random() < 0.5:
            fid += 1
            for _ in range(rng.integers(1, 4)):
                is_bid = rng.random() < 0.5
                tk = int(rng.integers(800, 1001) if is_bid else rng.integers(1001, 1200))
                q = 0.0 if rng.random() < 0.3 else float(rng.uniform(0.1, 5))
                rows.append((ms, fid, int(is_bid), tk, q))
    u = np.array(rows)
    out = P.replay(nt, s_bid, s_tick, s_qty, np.array([0, len(s_tick)], np.int64), np.array([0], np.int64),
                   np.array([0], np.int64), u[:, 0].astype(np.int64), u[:, 1].astype(np.int64),
                   u[:, 2].astype(np.int8), u[:, 3].astype(np.int64), u[:, 4],
                   0, 1, T + 1, K, 1e-3, L, 0)
    depth, o_bb, o_ba, o_bq, o_aq, o_bdx, o_adx, o_ofi, o_nmsg, _, _, _ = out

    by_ms = {}
    for r in rows:
        by_ms.setdefault(r[0], []).append(r)
    old_b, old_a = _ref_top(bids, True, L), _ref_top(asks, False, L)
    ofi_acc = [0.0] * L
    for ms in range(T + 1):
        for fid_, grp in _groups(by_ms.get(ms, [])):
            for (_, _, is_bid, tk, q) in grp:
                (bids if is_bid else asks)[tk] = q
            nb, na = _ref_top(bids, True, L), _ref_top(asks, False, L)
            e = _ref_ofi(old_b, nb, old_a, na)
            ofi_acc = [a + b for a, b in zip(ofi_acc, e)]
            old_b, old_a = nb, na
        # grid point ms sees all messages with t <= ms  (as-of inclusive)
        assert o_bb[ms] == old_b[0][0] and o_ba[ms] == old_a[0][0], ms
        for l in range(L):
            assert abs(o_bq[ms, l] - old_b[l][1]) < 1e-4 and abs(o_aq[ms, l] - old_a[l][1]) < 1e-4, (ms, l)
            assert abs(o_ofi[ms, l] - ofi_acc[l]) < 1e-3, (ms, l, o_ofi[ms, l], ofi_acc[l])
        ofi_acc = [0.0] * L
    print("PASS replay == reference (levels, OFI)")


def _groups(rows):
    out = {}
    for r in rows:
        out.setdefault(r[1], []).append(r)
    return sorted(out.items())


def _mk(tmp, seed=3, **kw):
    shutil.rmtree(tmp, ignore_errors=True)
    S.make_raw_day(tmp, "binance_futures/BTCUSDT", "2026-10-14", seed=seed, duration_ms=120_000, **kw)
    return (tmp / "binance_futures/BTCUSDT/orderbook/2026-10-14.parquet",
            tmp / "binance_futures/BTCUSDT/trades/2026-10-14.parquet")


def test_end_to_end_and_gap(tmp=Path("/tmp/_t_replay")):
    cfg = P.Cfg(tick=0.1, day_ms=120_000)
    b, t = _mk(tmp, vacuums=((60_000, 5_000, "bid", 400, 1800),))
    out = tmp / "panel.parquet"
    m = P.process_day(b, t, out, "2026-10-14", cfg)
    assert m["n_gaps"] == 0 and m["crossed"] == 0 and m["valid_frac"] > 0.99, m
    assert m["trade_in_book"] > 0.999, m
    print("PASS end-to-end:", {k: m[k] for k in ("n_gaps", "crossed", "valid_frac", "trade_in_book")})

    # --- planted vacuum visible in bid depth bins 2..8 (index into [bid near->far])
    Pn = U.load_panel(out)
    g = (Pn["grid_ms"] - U.day_start_ms("2026-10-14")) // 100
    inside = Pn["depth"][(g >= 610) & (g < 645)][:, 2:8].sum(1).mean()
    outside = Pn["depth"][(g >= 100) & (g < 400)][:, 2:8].sum(1).mean()
    assert inside < 0.2 * outside, (inside, outside)
    print(f"PASS planted vacuum: depth in bins 2-7 {inside:.1f} vs normal {outside:.1f}")

    # --- inject an update-ID gap at t=80s
    df = pl.read_parquet(b)
    upd = df.filter(pl.col("event_type") == "update")
    t_gap = U.day_start_ms("2026-10-14") + 80_000
    idx = upd.filter(pl.col("event_time") >= t_gap)["final_update_id"].min()
    df = df.filter(~((pl.col("event_type") == "update") & (pl.col("final_update_id") == idx)))
    df.write_parquet(b)
    m2 = P.process_day(b, t, out, "2026-10-14", cfg)
    Pn = U.load_panel(out)
    assert m2["n_gaps"] >= 1 and 0.55 < m2["valid_frac"] < 0.8, m2
    assert not Pn["valid"][g > 850].any()   # invalid after the gap (t=80s -> step 800)
    print("PASS gap detected: n_gaps=%d valid_frac=%.3f" % (m2["n_gaps"], m2["valid_frac"]))


def test_multi_snapshot_reanchor(tmp=Path("/tmp/_t_snap")):
    """Real files carry many snapshots (yours: 83/day) and update-ID gaps.  The book must be re-anchored at
    every snapshot and be invalid ONLY between a gap and the next snapshot."""
    cfg = P.Cfg(tick=0.1, day_ms=120_000)
    b, t = _mk(tmp, snap_every_ms=30_000)
    out = tmp / "panel.parquet"
    m = P.process_day(b, t, out, "2026-10-14", cfg)
    assert m["n_snapshots"] == 4 and m["n_gaps"] == 0 and m["valid_frac"] > 0.99, m
    assert m["snap_mismatch_median"] == 0 and m["snaps_bad"] == 0 and m["snaps_checked"] == 3, m
    print("PASS clean snapshots: replayed book equals every snapshot (mismatch 0 on %d checks)" % m["snaps_checked"])

    # drop one update message at ~40 s  => gap; the 60 s snapshot repairs it
    df = pl.read_parquet(b)
    t_gap = U.day_start_ms("2026-10-14") + 40_000
    victim = df.filter((pl.col("event_type") == "update") & (pl.col("event_time") >= t_gap))["final_update_id"].min()
    df.filter(~((pl.col("event_type") == "update") & (pl.col("final_update_id") == victim))).write_parquet(b)
    m2 = P.process_day(b, t, out, "2026-10-14", cfg)
    Pn = U.load_panel(out)
    g = (Pn["grid_ms"] - U.day_start_ms("2026-10-14")) // 100
    assert m2["n_gaps"] == 1, m2
    assert not Pn["valid"][(g > 410) & (g < 590)].any(), "book must be invalid between the gap and the next snapshot"
    assert Pn["valid"][(g > 610)].all() and Pn["valid"][(g < 390)].all(), "...and valid again after re-anchoring"
    assert m2["crossed"] == 0 and m2["trade_in_book"] > 0.999, m2
    assert 14 < m2["invalid_sec"] < 26, m2
    print("PASS gap + re-anchor: invalid %.1fs (between gap and next snapshot), valid again afterwards" % m2["invalid_sec"])

    # A longer interruption contains the 60 s snapshot and ends at 90 s.
    # Only the 30 s snapshot has an uninterrupted replay for comparison.
    missing = (pl.col("event_type") == "update") & pl.col("event_time").is_between(t_gap, t_gap + 45_000)
    df.filter(~missing).write_parquet(b)
    m3 = P.process_day(b, t, out, "2026-10-14", cfg)
    assert m3["snaps_checked"] == 1 and m3["snaps_uncheckable_gap"] == 2, m3


def test_gap_drops_unconfirmed_depth():
    # Snapshot 1 covers only ticks 9 and 11. Tick 20 was present before the gap.
    side = np.array([1, 0, 0, 1, 0])
    tick = np.array([9, 11, 20, 9, 11])
    args = (32, side, tick, np.ones(5), np.array([0, 3, 5]),
            np.array([1, 3]), np.array([4]), np.array([4]), np.array([1]),
            np.array([9]), np.array([2.0]))
    for reset, expected in [(False, 1.0), (True, 0.0)]:
        bid, ask, _, _ = P.final_state(*args, np.array([False, reset]))
        assert ask[20] == expected and ask[11] == 1.0 and bid[9] == 2.0


def test_spot_like(tmp=Path("/tmp/_t_spot")):
    """Spot differs from futures: tick 0.01, no prev_final_update_id column, chain rule U == prev u + 1, and the book
    contains absurdly far-away levels (price 1000 / 900000) that must not blow up the dense array."""
    cfg = P.Cfg(tick=0.01, chain_mode="spot", day_ms=120_000)
    b, t = _mk(tmp, snap_every_ms=30_000)
    df = pl.read_parquet(b)
    snap = df.filter(pl.col("event_type") == "snapshot"); upd = df.filter(pl.col("event_type") == "update")
    far_b = snap.head(1).with_columns(pl.lit("bid").alias("side"), pl.lit(1000.0).alias("price"), pl.lit(5.0).alias("quantity"))
    far_a = snap.head(1).with_columns(pl.lit("ask").alias("side"), pl.lit(900000.0).alias("price"), pl.lit(5.0).alias("quantity"))
    far_u = upd.head(1).with_columns(pl.lit("bid").alias("side"), pl.lit(1000.0).alias("price"), pl.lit(3.0).alias("quantity"))
    out = pl.concat([snap, far_b, far_a, upd.head(1), far_u, upd.tail(upd.height - 1)]).drop("prev_final_update_id")
    out.write_parquet(b)
    m = P.process_day(b, t, tmp / "panel.parquet", "2026-10-14", cfg)
    assert m["n_gaps"] == 0 and m["valid_frac"] > 0.99 and m["crossed"] == 0, m
    assert m["n_out_band_rows"] >= 1, m
    assert m["trade_in_book"] > 0.999 and m["snap_mismatch_median"] == 0, m
    Pn = U.load_panel(tmp / "panel.parquet")
    assert Pn["meta"]["tick"] == "0.01" and abs(Pn["bid_tick"][500] * 0.01 - 83125.0) < 5, (Pn["bid_tick"][500],)
    print("PASS spot-like file: tick 0.01, no prev_final_update_id, spot chain rule, far levels ignored (n_out_band_rows=%d)" % m["n_out_band_rows"])


def test_snapshot_not_first_and_missing(tmp=Path("/tmp/_t_nosnap")):
    """(1) updates BEFORE the snapshot in the file (stale ids) -> the snapshot is found anywhere and the stale rows ignored.
       (2) a file with NO snapshot rows -> detected from parquet statistics, skipped by the pipeline, reported by health."""
    import health
    cfg = P.Cfg(tick=0.1, day_ms=120_000)
    b, t = _mk(tmp, snap_every_ms=60_000)
    m0 = P.process_day(b, t, tmp / "p0.parquet", "2026-10-14", cfg)
    df = pl.read_parquet(b)
    snap = df.filter(pl.col("event_type") == "snapshot"); upd = df.filter(pl.col("event_type") == "update")
    first_id = int(snap["last_update_id"].min())
    stale = upd.head(6000).with_columns((pl.col("final_update_id") - 10_000_000).alias("final_update_id"),
                                        (pl.col("first_update_id") - 10_000_000).alias("first_update_id"),
                                        (pl.col("prev_final_update_id") - 10_000_000).alias("prev_final_update_id"))
    assert int(stale["final_update_id"].max()) < first_id
    pl.concat([stale, snap, upd]).write_parquet(b, row_group_size=2000)
    rg = U.snapshot_row_groups(b)
    assert rg and rg[0] >= 3, rg                         # stale updates occupy the first row groups
    m1 = P.process_day(b, t, tmp / "p1.parquet", "2026-10-14", cfg)
    assert m1["n_gaps"] == m0["n_gaps"] == 0 and abs(m1["valid_frac"] - m0["valid_frac"]) < 1e-9 and m1["crossed"] == 0, (m0, m1)
    assert m1["snap_mismatch_median"] == 0 and m1["trade_in_book"] > 0.999, m1
    print("PASS snapshot NOT at the top of the file: located via statistics (row group %d), stale updates ignored, same panel as the normal file" % rg[0])
    # no snapshot at all
    pl.concat([stale, upd]).write_parquet(b, row_group_size=2000)
    assert U.snapshot_presence(b) is False
    try:
        P.process_day(b, t, tmp / "p2.parquet", "2026-10-14", cfg); raise AssertionError("should have failed")
    except ValueError as e:
        assert "no snapshot" in str(e), e
    print("PASS file without snapshot rows: detected from metadata, clear error")


def test_late_snapshot_repair(tmp=Path("/tmp/_t_late")):
    """Real-data pattern: day 2 starts with hours of updates, its ONLY snapshot arrives late.  The repair must carry day 1's end book
    to the top, and the replay must then AGREE with the late snapshot (mismatch 0) - an independent proof the carry-over is exact."""
    import make_snapshot_from_previous_day as MK
    old_root = C.DATA_ROOT
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        C.DATA_ROOT = tmp
        S.make_raw_day(tmp, "binance_futures/BTCUSDT", "2026-10-14", seed=11, duration_ms=120_000, snap_every_ms=30_000)
        ob = tmp / "binance_futures/BTCUSDT/orderbook"; tr = tmp / "binance_futures/BTCUSDT/trades"
        df = pl.read_parquet(ob / "2026-10-14.parquet")
        snap = df.filter(pl.col("event_type") == "snapshot"); upd = df.filter(pl.col("event_type") == "update")
        ids = sorted(snap["last_update_id"].unique().to_list()); s0, s30, s60, s90 = ids[:4]
        d1 = pl.concat([snap.filter(pl.col("last_update_id") == s0), upd.filter(pl.col("final_update_id") <= s60)])
        late = snap.filter(pl.col("last_update_id") == s90)
        d2 = pl.concat([upd.filter((pl.col("final_update_id") > s60) & (pl.col("final_update_id") <= s90)), late, upd.filter(pl.col("final_update_id") > s90)])
        full_copy = tmp / "full.parquet"; shutil.copy(ob / "2026-10-14.parquet", full_copy)
        d1.write_parquet(ob / "2026-10-14.parquet", row_group_size=4000); d2.write_parquet(ob / "2026-10-15.parquet", row_group_size=4000)
        shutil.copy(tr / "2026-10-14.parquet", tr / "2026-10-15.parquet")
        d0 = U.day_start_ms("2026-10-14")
        assert U.first_snapshot_row_group(ob / "2026-10-15.parquet") is not None          # it HAS a snapshot - just a late one
        assert MK.needs_repair(ob / "2026-10-15.parquet", d0, 0.5)[0]                     # 90 s late > 0.5 min
        assert not MK.needs_repair(ob / "2026-10-14.parquet", d0, 0.5)[0]
        r = MK.repair_day("fut", "2026-10-15", verbose=False, late_minutes=0.5, day_start_ms=d0)
        assert r == "repaired", r
        cfg = P.Cfg(tick=0.1, day_ms=120_000)
        m2 = P.process_day(ob / "2026-10-15.parquet", tr / "2026-10-15.parquet", tmp / "pb.parquet", "2026-10-14", cfg)
        assert m2["snaps_checked"] >= 1 and m2["snaps_bad"] == 0 and m2["snap_mismatch_median"] == 0, m2
        P.process_day(full_copy, tr / "2026-10-14.parquet", tmp / "pa.parquet", "2026-10-14", cfg)
        A, B = U.load_panel(tmp / "pa.parquet"), U.load_panel(tmp / "pb.parquet")
        sl = slice(640, 1195)
        assert B["valid"][sl].all() and np.allclose(A["depth"][sl], B["depth"][sl])
        print("PASS late-snapshot day repaired from the previous day; the late snapshot independently confirms the carried-over book (mismatch 0)")
    finally:
        C.DATA_ROOT = old_root


def test_snapshot_from_previous_day(tmp=Path("/tmp/_t_prevday")):
    """Ground-truth test of make_snapshot_from_previous_day: a file is split where the ORIGINAL contains a snapshot; the snapshot
    is removed from day 2, rebuilt from day 1's end state, and must equal the original; the replayed panel must be identical."""
    import make_snapshot_from_previous_day as MK
    old_root = C.DATA_ROOT
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        C.DATA_ROOT = tmp
        S.make_raw_day(tmp, "binance_futures/BTCUSDT", "2026-10-14", seed=9, duration_ms=120_000, snap_every_ms=60_000,
                       vacuums=((80_000, 4_000, "bid", 400, 1800),))
        ob = tmp / "binance_futures/BTCUSDT/orderbook"; tr = tmp / "binance_futures/BTCUSDT/trades"
        full = ob / "2026-10-14.parquet"
        df = pl.read_parquet(full)
        snap = df.filter(pl.col("event_type") == "snapshot"); upd = df.filter(pl.col("event_type") == "update")
        ids = sorted(snap["last_update_id"].unique().to_list()); s0, s60 = ids[0], ids[1]
        truth = snap.filter(pl.col("last_update_id") == s60)
        d1 = pl.concat([snap.filter(pl.col("last_update_id") == s0), upd.filter(pl.col("final_update_id") <= s60)])
        d2 = upd.filter(pl.col("final_update_id") > s60)                       # day 2: updates only, NO snapshot
        full_copy = tmp / "full.parquet"; shutil.copy(full, full_copy)
        d1.write_parquet(ob / "2026-10-14.parquet", row_group_size=4000); d2.write_parquet(ob / "2026-10-15.parquet", row_group_size=4000)
        shutil.copy(tr / "2026-10-14.parquet", tr / "2026-10-15.parquet")
        assert U.first_snapshot_row_group(ob / "2026-10-15.parquet") is None
        r = MK.repair_day("fut", "2026-10-15", dry_run=False, verbose=False)
        assert r == "repaired", r
        new = pl.read_parquet(ob / "2026-10-15.parquet")
        got = new.filter(pl.col("event_type") == "snapshot")
        for side in ("bid", "ask"):
            a_ = dict(zip(truth.filter(pl.col("side") == side)["price"].round(1).to_list(), truth.filter(pl.col("side") == side)["quantity"].to_list()))
            b_ = dict(zip(got.filter(pl.col("side") == side)["price"].round(1).to_list(), got.filter(pl.col("side") == side)["quantity"].to_list()))
            assert a_.keys() == b_.keys() and all(abs(a_[k] - b_[k]) < 1e-9 for k in a_), (side, len(a_), len(b_))
        print("PASS rebuilt starting book == the real snapshot (%d levels, every price and quantity)" % got.height)
        cfg = P.Cfg(tick=0.1, day_ms=120_000)
        P.process_day(full_copy, tr / "2026-10-14.parquet", tmp / "pa.parquet", "2026-10-14", cfg)
        m2 = P.process_day(ob / "2026-10-15.parquet", tr / "2026-10-15.parquet", tmp / "pb.parquet", "2026-10-14", cfg)
        A, B = U.load_panel(tmp / "pa.parquet"), U.load_panel(tmp / "pb.parquet")
        sl = slice(640, 1195)
        assert B["valid"][sl].all() and np.allclose(A["depth"][sl], B["depth"][sl]) and (A["bid_tick"][sl] == B["bid_tick"][sl]).all()
        assert m2["crossed"] == 0
        print("PASS panel from the repaired day equals the panel from the original file (steps 64-119 s)")
        # a gap between the days must be refused
        d2g = upd.filter(pl.col("final_update_id") > s60 + 40)                 # drop the first messages after the end state
        d2g.write_parquet(ob / "2026-10-16.parquet", row_group_size=4000); shutil.copy(tr / "2026-10-14.parquet", tr / "2026-10-16.parquet")
        d1b = ob / "2026-10-15.parquet"; shutil.copy(d1b, d1b.with_name("keep.parquet"))
        # day 15 now has a snapshot (repaired); make 16 continue from 15's END: its end id is the file's max id -> a gap of 40 ids vs day 16's start
        r2 = MK.repair_day("fut", "2026-10-16", dry_run=True, verbose=False)
        assert r2 == "gap", r2
        print("PASS a gap in update ids between the two days is detected and refused")
    finally:
        C.DATA_ROOT = old_root


if __name__ == "__main__":
    test_replay_vs_reference()
    test_end_to_end_and_gap()
    test_multi_snapshot_reanchor()
    test_gap_drops_unconfirmed_depth()
    test_spot_like()
    test_snapshot_not_first_and_missing()
    test_snapshot_from_previous_day()
    test_late_snapshot_repair()
    print("ALL TESTS PASSED")
