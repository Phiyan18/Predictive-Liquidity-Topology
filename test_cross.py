"""Stage-B self-tests on synthetic data (run before trusting cross-venue results)."""
from __future__ import annotations
import shutil
from pathlib import Path
import numpy as np
import config as C

ROOT = Path("/tmp/_t_cross")
shutil.rmtree(ROOT, ignore_errors=True)
C.DATA_ROOT, C.WORK = ROOT / "Data", ROOT / "work"
C.INSTRUMENTS["spot"] = C.Instrument("spot", "binance_spot/BTCUSDT", 0.1, "spot")
import align_venues as AV, tda_cross as TC, process_day as PD, synthetic as S, common as U

DAY = "2026-10-14"


def test_lead_lag_and_gg():
    rng = np.random.default_rng(0)
    n = 20000
    A = np.cumsum(rng.normal(0, 1, n))                 # A = efficient price
    B = np.r_[np.zeros(3), A[:-3]] + rng.normal(0, 0.05, n)   # B copies A with a 3-step delay
    ll = AV.lead_lag(np.diff(A), np.diff(B), 10)
    best = ll.sort("corr", descending=True).row(0, named=True)
    print("lead-lag peak at", best["lag_steps"], "(planted: A leads B by 3)")
    assert best["lag_steps"] == 3
    w = AV.gonzalo_granger(np.c_[A, B] + 10.0)
    print("Gonzalo-Granger weights (A,B):", np.round(w, 3), "(planted: A dominates price discovery)")
    assert w[0] > 0.8
    print("PASS lead-lag + Gonzalo-Granger")


def _panel(inst, seed, vac):
    S.make_raw_day(ROOT / "raw", "x", DAY, seed=seed, duration_ms=120_000, vacuums=vac)
    cfg = PD.Cfg(tick=0.1, day_ms=120_000)
    out = C.work_dir(inst, "panel") / f"{DAY}.parquet"
    PD.process_day(ROOT / "raw/x/orderbook" / f"{DAY}.parquet", ROOT / "raw/x/trades" / f"{DAY}.parquet", out, DAY, cfg)


def test_cross_tda():
    vac = ((60_000, 5_000, "bid", 400, 1800),)
    _panel("fut", 1, vac)
    _panel("spot", 2, vac)                              # vacuum in BOTH venues, same prices
    both = TC.day_cross(["fut", "spot"], DAY)
    _panel("spot", 3, ())                               # vacuum in ONE venue only
    one = TC.day_cross(["fut", "spot"], DAY)
    step = (both["grid_ms"].to_numpy() - U.day_start_ms(DAY)) // 100
    m = (step >= 640) & (step < 648)
    nb, no = both["x_nv_low"].to_numpy()[m].mean(), one["x_nv_low"].to_numpy()[m].mean()
    print("venues with vacuum (latest rows): both-venue vacuum %.2f | one-venue vacuum %.2f | normal %.2f" %
          (nb, no, both["x_nv_low"].to_numpy()[step < 500].mean()))
    assert nb == 2 and no == 1
    assert both["x_h0_maxp"].to_numpy()[m].mean() > 2 * both["x_h0_maxp"].to_numpy()[step < 500].mean()
    print("PASS cross-venue vacuum: counted per venue, persistence high")
    cp = AV.cross_panel("fut", "spot", DAY)
    assert cp.height > 0 and "basis_bps" in cp.columns
    print("PASS cross_panel / basis")


if __name__ == "__main__":
    test_lead_lag_and_gg()
    test_cross_tda()
    print("ALL CROSS TESTS PASSED")
