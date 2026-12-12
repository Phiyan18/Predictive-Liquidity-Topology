"""
Phase 1 - run this FIRST on one real day.  STREAMING: reads the file in 1M-row batches, so it needs ~1-2 GB of RAM
even for 140M+ rows (the old version loaded everything and froze 16 GB laptops).
    python inspect_day.py --day 2026-10-14        (or: python run_pipeline.py inspect --day 2026-10-14)
"""
from __future__ import annotations
import argparse, time
from collections import Counter
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import config as C

COLS = ["received_time", "event_time", "event_type", "first_update_id", "final_update_id", "prev_final_update_id",
        "last_update_id", "side", "price", "quantity"]


def num(col, dtype):
    return pc.cast(col, dtype).fill_null(-1 if pa.types.is_integer(dtype) else 0).to_numpy(zero_copy_only=False)


def low(col):
    return pc.utf8_lower(pc.utf8_trim_whitespace(pc.cast(col, pa.string())))


def main(inst: str, day: str, batch_rows: int = 1_000_000):
    ins = C.INSTRUMENTS[inst]
    bp, tp = C.raw_path(inst, "orderbook", day), C.raw_path(inst, "trades", day)
    t0 = time.time()
    pf = pq.ParquetFile(bp)
    print("=" * 8, f"ORDERBOOK {bp.name}", "=" * 8)
    print("rows", pf.metadata.num_rows, "| row groups", pf.metadata.num_row_groups, "| size MB", round(bp.stat().st_size / 1e6, 1))
    print("RAW dtypes:", {f.name: str(f.type) for f in pf.schema_arrow})
    ev = Counter(); snaps = {}                     # id -> [rows, t, minpx, maxpx, bid_max, ask_min]
    head = []; n_upd = n_zero = n_neg = 0
    carry = None; n_msg = n_rows_msg_max = 0; fid_dec = 0; chain_fut = chain_spot = 0; t_dec = 0
    last_msg_t = None; tmin, tmax = None, None; hours = np.zeros(24, np.int64); offs = []
    rows_in_cur = 0; row_counts = []
    for bi, batch in enumerate(pf.iter_batches(batch_size=batch_rows, columns=COLS)):
        evc = low(batch["event_type"])
        for k, v in zip(*[x.to_pylist() for x in pc.value_counts(evc).flatten()]):
            ev[k] += v
        is_snap = pc.equal(evc, "snapshot").to_numpy(zero_copy_only=False)
        price = num(batch["price"], pa.float64()); qty = num(batch["quantity"], pa.float64())
        side_bid = pc.equal(low(batch["side"]), "bid").to_numpy(zero_copy_only=False)
        et = num(batch["event_time"], pa.int64())
        n_neg += int((qty < 0).sum())
        if is_snap.any():
            lid = num(batch["last_update_id"], pa.int64())
            for sid in np.unique(lid[is_snap]):
                m = is_snap & (lid == sid)
                r = snaps.setdefault(int(sid), [0, int(et[m][0]), np.inf, -np.inf, -np.inf, np.inf])
                r[0] += int(m.sum()); r[2] = min(r[2], price[m].min()); r[3] = max(r[3], price[m].max())
                if (m & side_bid).any(): r[4] = max(r[4], price[m & side_bid].max())
                if (m & ~side_bid).any(): r[5] = min(r[5], price[m & ~side_bid].min())
        m = ~is_snap
        if m.any():
            fid = num(batch["final_update_id"], pa.int64())[m]; pu = num(batch["prev_final_update_id"], pa.int64())[m]
            fu = num(batch["first_update_id"], pa.int64())[m]; t = et[m]; q = qty[m]
            n_upd += len(fid); n_zero += int((q == 0).sum())
            if len(head) < 15:
                idx = np.nonzero(m)[0][:15 - len(head)]
                for i in idx:
                    head.append((int(et[i]), evc[i].as_py(), int(num(batch["final_update_id"], pa.int64())[i]),
                                 int(num(batch["prev_final_update_id"], pa.int64())[i]), "bid" if side_bid[i] else "ask",
                                 float(price[i]), float(qty[i])))
            fid_dec += int((np.diff(fid) < 0).sum()) + (1 if carry is not None and fid[0] < carry else 0)
            start = np.ones(len(fid), bool); start[1:] = fid[1:] != fid[:-1]
            if carry is not None and fid[0] == carry:
                start[0] = False
            si = np.nonzero(start)[0]
            mf = fid[si]; prev = np.concatenate([[carry if carry is not None else -1], mf[:-1]])
            ok_prev = prev >= 0
            chain_fut += int(((pu[si] != prev) & ok_prev).sum()); chain_spot += int(((fu[si] != prev + 1) & ok_prev).sum())
            n_msg += len(si); carry = int(fid[-1])
            mt = t[si]
            t_dec += int((np.diff(mt) < 0).sum()); tmin = int(mt.min()) if tmin is None else min(tmin, int(mt.min()))
            tmax = int(mt.max()) if tmax is None else max(tmax, int(mt.max()))
            hours += np.bincount(((t // 3_600_000) % 24).astype(np.int64), minlength=24)
            rt = num(batch["received_time"], pa.int64())[m][::997].astype(np.float64)
            offs.append(rt / 1e6 - t[::997])
        if bi % 20 == 0:
            print(f"  ...batch {bi}  ({(bi + 1) * batch_rows / 1e6:.0f}M rows, {time.time() - t0:.0f}s)", flush=True)

    print("\nevent types:", dict(ev))
    ids = sorted(snaps)
    print(f"snapshots: {len(ids)}   rows/snapshot min {min(v[0] for v in snaps.values())} median "
          f"{int(np.median([v[0] for v in snaps.values()]))} max {max(v[0] for v in snaps.values())}")
    ts = np.array([snaps[i][1] for i in ids]) / 1000.0
    if len(ts) > 1:
        print("snapshot spacing seconds: median %.0f  min %.0f  max %.0f" % (np.median(np.diff(ts)), np.diff(ts).min(), np.diff(ts).max()))
    f = snaps[ids[0]]
    print(f"first snapshot: id {ids[0]} rows {f[0]} price {f[2]}..{f[3]}  best bid {f[4]} / best ask {f[5]}  "
          f"spread {f[5] - f[4]:.4f}  crossed={f[4] >= f[5]}   (tick in config = {ins.tick})")
    l = snaps[ids[-1]]
    print(f"last  snapshot: id {ids[-1]} rows {l[0]} price {l[2]}..{l[3]}   "
          "<- if rows/range are far smaller than the first, later snapshots are depth-limited (handled)")
    print("\nFIRST UPDATE ROWS  (event_time, event_type, final_update_id, prev_final_update_id, side, price, qty):")
    for r in head:
        print("  ", r)
    print(f"\nupdate rows {n_upd:,} | messages {n_msg:,} | rows/message {n_upd / max(n_msg, 1):.1f}")
    print("zero-quantity share of update rows: %.2f%%  (needed for level removal)" % (100 * n_zero / max(n_upd, 1)))
    print("negative quantities:", n_neg)
    print("final_update_id decreases in file order:", fid_dec, "(0 = file already in update-id order)")
    print("message event_time decreases:", t_dec)
    print(f"chain breaks  futures-rule(pu==prev u): {chain_fut}   spot-rule(U==prev u+1): {chain_spot}   "
          f"(config chain_mode='{ins.chain_mode}')   <- real gaps; each invalidates the book until the next snapshot")
    if tmin is not None:
        print("update time span UTC ms %d .. %d  (%.2f h)" % (tmin, tmax, (tmax - tmin) / 3.6e6))
    if offs:
        o = np.concatenate(offs)
        print("received - event (ms): p5 %.1f median %.1f p95 %.1f  <- roughly constant => recorder offset; use event_time" %
              tuple(np.percentile(o, [5, 50, 95])))
    print("update rows per UTC hour: min %d max %d" % (hours.min(), hours.max()))

    print("\n" + "=" * 8, f"TRADES {tp.name}", "=" * 8)
    tr = pq.read_table(tp)
    print("rows", tr.num_rows, "| size MB", round(tp.stat().st_size / 1e6, 1))
    print("RAW dtypes:", {f.name: str(f.type) for f in tr.schema})
    tid = num(tr["trade_id"], pa.int64()); px = num(tr["price"], pa.float64()); q = num(tr["quantity"], pa.float64())
    ibm = tr["is_buyer_maker"]
    ibm = (pc.equal(low(ibm), "true") if not pa.types.is_boolean(ibm.type) else ibm).to_numpy(zero_copy_only=False)
    print("first trades:", [(int(a), float(b), float(c), bool(d)) for a, b, c, d in zip(tid[:5], px[:5], q[:5], ibm[:5])])
    print("trade_id gaps (diff != 1):", int((np.diff(tid) != 1).sum()), "| duplicates:", int(len(tid) - len(np.unique(tid))))
    print("is_buyer_maker true share: %.3f  (true = SELLER was the aggressor)" % ibm.mean())
    print("price range", px.min(), px.max(), "| median qty", float(np.median(q)))
    off = num(tr["received_time"], pa.int64()).astype(np.float64) / 1e6 - num(tr["trade_time"], pa.int64()).astype(np.float64)
    print("received - trade_time (ms): p5 %.1f median %.1f p95 %.1f" % tuple(np.percentile(off, [5, 50, 95])))

    print("\n" + "=" * 8, "VERDICT", "=" * 8)
    bad = False
    if "snapshot" not in ev:
        print("!! no event_type == 'snapshot' -> set Cfg.snap_label in process_day.py"); bad = True
    if n_zero == 0:
        print("!! no zero-quantity updates: level removal semantics unclear"); bad = True
    if fid_dec:
        print("!! update ids not in order: process_day will sort (needs more RAM)")
    print("FIX THE '!!' LINES FIRST" if bad else "OK to run process_day")
    print(f"(took {time.time() - t0:.0f}s)   Next: python run_pipeline.py panel --days {day} --workers 1")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", default=C.PRIMARY)
    ap.add_argument("--day", required=True)
    ap.add_argument("--batch-rows", type=int, default=1_000_000)
    a = ap.parse_args()
    main(a.inst, a.day, a.batch_rows)
