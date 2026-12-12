"""
Synthetic raw day (same schema as the provider files) with PLANTED liquidity vacuums.
Used by the tests (Phase 5): the pipeline must detect planted vacuums and must NOT fire on
control days. Also useful for timing the pipeline without touching real data.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import polars as pl
import common as U

MID0 = 831250        # ticks (tick=0.1 -> 83125.0)
HALF = 4500          # ticks of book on each side (~54 bps)


def make_raw_day(root: Path, folder: str, day: str, seed: int = 0, duration_ms: int = 600_000,
                 vacuums: tuple = (), msg_rate: float = 150.0, trade_rate: float = 25.0,
                 sweeps: tuple = (), jumps: tuple = (), snap_every_ms: int = 0) -> dict:
    """vacuums: tuple of (start_ms, length_ms, side['bid'|'ask'], off_lo, off_hi) in ticks from touch.
       sweeps : tuple of (time_ms, side['sell'|'buy'])  -> big aggressive trade burst."""
    rng = np.random.default_rng(seed)
    d0 = U.day_start_ms(day)
    bid = np.zeros(MID0 + HALF + 10); ask = np.zeros(MID0 + HALF + 10)
    lo, hi = MID0 - HALF, MID0 + HALF
    base = lambda n: rng.lognormal(0.0, 0.6, n) * 0.8
    bid[lo:MID0] = base(MID0 - lo)
    ask[MID0 + 1:hi + 1] = base(hi - MID0)
    bb, ba = MID0 - 1, MID0 + 1
    bid[MID0] = 0.0

    snap_t = d0 - 154
    fid = 11_810_148_110_853
    snap_id = fid
    brows = []        # (event_time, final, first, prev, side, price_tick, qty)
    srows = [(snap_t, snap_id, "bid" if bid[t] > 0 else "ask", t, bid[t] if bid[t] > 0 else ask[t])
             for t in list(np.nonzero(bid)[0]) + list(np.nonzero(ask)[0])]

    n_msg = int(duration_ms / 1000 * msg_rate)
    times = np.sort(rng.uniform(0, duration_ms, n_msg)).astype(np.int64)
    trades = []
    tid = 8_169_752_761
    vac_active = []     # (end_ms, side, lo_tick, hi_tick, saved_levels)
    events = [(int(t), "msg") for t in times]
    events += [(int(t), "trade") for t in np.sort(rng.uniform(0, duration_ms, int(duration_ms / 1000 * trade_rate)))]
    for (s, ln, side, olo, ohi) in vacuums:
        events.append((int(s), ("vac_on", s, ln, side, olo, ohi)))
        events.append((int(s + ln), ("vac_off", s, ln, side, olo, ohi)))
    for (s, side) in sweeps:
        events.append((int(s), ("sweep", side)))
    for (s, side, ticks) in jumps:
        events.append((int(s), ("jump", side, ticks)))
    if snap_every_ms:
        for s in range(snap_every_ms, duration_ms, snap_every_ms):
            events.append((int(s), ("snap",)))
    events.sort(key=lambda e: e[0])
    saved = {}
    blocked = []       # (side, lo_tick, hi_tick) ranges where random refills are suppressed

    def emit(t, rows):
        nonlocal fid
        prev = fid
        fid += int(rng.integers(1, 4))
        first = prev + 1
        for (side, tk, q) in rows:
            brows.append((d0 + t, fid, first, prev, side, tk, float(q)))

    def is_blocked(side, tk):
        return any(s == side and a <= tk <= b for (s, a, b) in blocked)

    for (t, ev) in events:
        if isinstance(ev, str) and ev == "msg":
            rows = []
            for _ in range(int(rng.integers(1, 4))):
                side = "bid" if rng.random() < 0.5 else "ask"
                off = int(min(rng.geometric(0.004), HALF - 5))
                tk = (bb - off) if side == "bid" else (ba + off)
                if tk <= lo or tk >= hi or is_blocked(side, tk):
                    continue
                arr = bid if side == "bid" else ask
                q = 0.0 if (rng.random() < 0.15 and tk not in (bb, ba)) else float(base(1)[0])
                arr[tk] = q
                rows.append((side, tk, q))
            if rng.random() < 0.05:                              # small price move
                if rng.random() < 0.5 and bb + 1 < ba - 1:
                    bid[bb + 1] = float(base(1)[0]); rows.append(("bid", bb + 1, bid[bb + 1])); bb += 1
                elif ba - 1 > bb + 1:
                    ask[ba - 1] = float(base(1)[0]); rows.append(("ask", ba - 1, ask[ba - 1])); ba -= 1
            if rows:
                emit(t, rows)
        elif isinstance(ev, str) and ev == "trade":
            tid += 1
            buyer_aggr = rng.random() < 0.5
            px = ask[ba] and ba or ba
            trades.append((d0 + t, tid, (ba if buyer_aggr else bb), float(rng.lognormal(-3.5, 1.0)),
                           (not buyer_aggr)))
        elif ev[0] == "vac_on":
            _, s, ln, side, olo, ohi = ev
            arr = bid if side == "bid" else ask
            a, b = ((bb - ohi, bb - olo) if side == "bid" else (ba + olo, ba + ohi))
            saved[s] = (side, a, b, arr[a:b + 1].copy())
            arr[a:b + 1] = 0.0
            blocked.append((side, a, b))
            emit(t, [(side, tk, 0.0) for tk in range(a, b + 1)])
        elif ev[0] == "vac_off":
            _, s, ln, side, olo, ohi = ev
            side, a, b, old = saved[s]
            arr = bid if side == "bid" else ask
            arr[a:b + 1] = old
            blocked[:] = [x for x in blocked if x != (side, a, b)]
            emit(t, [(side, a + i, old[i]) for i in range(len(old))])
        elif ev[0] == "snap":                      # full-book snapshot at the current update id (mid-day re-sync)
            for tk in np.nonzero(bid)[0]:
                srows.append((d0 + t, fid, "bid", int(tk), float(bid[tk])))
            for tk in np.nonzero(ask)[0]:
                srows.append((d0 + t, fid, "ask", int(tk), float(ask[tk])))
        elif ev[0] == "jump":                      # best levels vanish -> price gaps through them
            side, ticks = ev[1], ev[2]
            arr = bid if side == "bid" else ask
            rows = []
            tk = bb if side == "bid" else ba
            for _ in range(ticks):
                if arr[tk] > 0:
                    arr[tk] = 0.0; rows.append((side, tk, 0.0))
                tk = tk - 1 if side == "bid" else tk + 1
            if side == "bid":
                bb = int(np.nonzero(bid[:bb + 1])[0].max())
            else:
                ba = int(ba + np.nonzero(ask[ba:])[0].min())
            emit(t, rows)
        elif ev[0] == "sweep":
            side = ev[1]
            for i in range(12):
                tid += 1
                trades.append((d0 + t + i, tid, (bb if side == "sell" else ba), float(rng.lognormal(-1.0, 0.5)),
                               side == "sell"))

    nb = len(brows)
    book = pl.DataFrame({
        "received_time": [s[0] * 1_000_000 for s in srows] + [r[0] * 1_000_000 + 135_000_000 for r in brows],
        "event_time": [s[0] for s in srows] + [r[0] for r in brows],
        "transaction_time": [None] * (len(srows) + nb),
        "symbol": ["BTCUSDT"] * (len(srows) + nb),
        "event_type": ["snapshot"] * len(srows) + ["update"] * nb,
        "first_update_id": [None] * len(srows) + [r[2] for r in brows],
        "final_update_id": [s[1] for s in srows] + [r[1] for r in brows],
        "prev_final_update_id": [None] * len(srows) + [r[3] for r in brows],
        "last_update_id": [s[1] for s in srows] + [None] * nb,
        "side": [s[2] for s in srows] + [r[4] for r in brows],
        "price": [s[3] / 10 for s in srows] + [r[5] / 10 for r in brows],
        "quantity": [s[4] for s in srows] + [r[6] for r in brows],
        "order_count": [None] * (len(srows) + nb),
    }, schema_overrides={"transaction_time": pl.Int64, "first_update_id": pl.Int64,
                         "prev_final_update_id": pl.Int64, "last_update_id": pl.Int64,
                         "order_count": pl.Int64})
    tr = pl.DataFrame({
        "received_time": [t[0] * 1_000_000 + 135_000_000 for t in trades],
        "event_time": [t[0] for t in trades],
        "symbol": ["BTCUSDT"] * len(trades),
        "trade_id": [t[1] for t in trades],
        "price": [t[2] / 10 for t in trades],
        "quantity": [t[3] for t in trades],
        "trade_time": [t[0] for t in trades],
        "is_buyer_maker": [t[4] for t in trades],
        "order_type": ["MARKET"] * len(trades),
    })
    (root / folder / "orderbook").mkdir(parents=True, exist_ok=True)
    (root / folder / "trades").mkdir(parents=True, exist_ok=True)
    book.write_parquet(root / folder / "orderbook" / f"{day}.parquet")
    tr.write_parquet(root / folder / "trades" / f"{day}.parquet")
    return dict(n_msgs=len({r[1] for r in brows}), n_trades=len(trades))
