"""
Phase 5 - the TDA pipeline must detect PLANTED vacuums and stay quiet on controls.
  python test_tda.py
"""
from __future__ import annotations
import shutil
from pathlib import Path
import numpy as np
import polars as pl
import process_day as P
import synthetic as S
import tda_features as T
import common as U
import config as C

DAY = "2026-10-14"


def _panel(tmp, seed, **kw):
    shutil.rmtree(tmp, ignore_errors=True)
    S.make_raw_day(tmp, "binance_futures/BTCUSDT", DAY, seed=seed, duration_ms=120_000, **kw)
    out = tmp / "panel.parquet"
    P.process_day(tmp / "binance_futures/BTCUSDT/orderbook" / f"{DAY}.parquet",
                  tmp / "binance_futures/BTCUSDT/trades" / f"{DAY}.parquet", out, DAY,
                  P.Cfg(tick=0.1, day_ms=120_000))
    return out


def test_detects_vacuum_and_controls():
    vac = ((60_000, 5_000, "bid", 400, 1800),)
    p_v = _panel(Path("/tmp/_t_tda_v"), 11, vacuums=vac)
    p_c = _panel(Path("/tmp/_t_tda_c"), 12)                 # control: no vacuum
    fv, fc = T.day_tda(p_v), T.day_tda(p_c)
    t0 = U.day_start_ms(DAY)
    step = (fv["grid_ms"].to_numpy() - t0) // 100
    inside = fv.filter(pl.Series((step >= 620) & (step < 648)))     # windows fully inside vacuum
    base = fv.filter(pl.Series(step < 540))
    print("lo_h0_maxp  vacuum windows %.3f | normal windows %.3f | control-day mean %.3f max %.3f" %
          (inside["lo_h0_maxp"].mean(), base["lo_h0_maxp"].mean(), fc["lo_h0_maxp"].mean(), fc["lo_h0_maxp"].max()))
    onset = fv.filter(pl.Series((step >= 600) & (step < 612)))
    print("lo_h0_bneck vacuum onset max %.3f | normal windows mean %.3f" %
          (onset["lo_h0_bneck"].max(), base["lo_h0_bneck"].fill_nan(None).drop_nulls().mean()))
    print("lo_h0_betti@0.25 vacuum %.2f | normal %.2f" %
          (inside["lo_h0_betti@0.25"].mean(), base["lo_h0_betti@0.25"].mean()))
    # the planted vacuum must stand far above anything on the control day (dose-response sanity)
    assert inside["lo_h0_maxp"].mean() > 2 * base["lo_h0_maxp"].mean()
    assert inside["lo_h0_maxp"].min() > fc["lo_h0_maxp"].max()
    assert onset["lo_h0_bneck"].max() > 3 * base["lo_h0_bneck"].fill_nan(None).drop_nulls().mean()
    # localisation: deepest basin on the bid side, ~ 400-1800 ticks = 5-22 bps from mid
    d = inside["lo_min_loc_dist_bps"].drop_nulls()
    print("located basin distance (bps) median %.1f (planted: -5 .. -22)" % d.median())
    assert -25 < d.median() < -4
    print("PASS planted vacuum detected, not on control, localised on the correct side")


def test_null_shuffle():
    """Null: shuffle the cells of a vacuum window (same depth marginals, no spatial structure).
    A contiguous vacuum is ONE connected low-depth component (Betti-0 = 1 at a low level); the
    shuffled window shatters it into many. Depth marginals alone cannot make that distinction."""
    vac = ((60_000, 5_000, "bid", 400, 1800),)
    p_v = _panel(Path("/tmp/_t_tda_v"), 11, vacuums=vac)
    Pn = U.load_panel(p_v)
    D = U.profile_order(Pn["depth"])
    K = D.shape[1] // 2
    Z = T.surface(D, 640, 50)
    freal, _ = T.window_features(Z, C.PROTO, None, K)
    rng = np.random.default_rng(0)
    sh = []
    for _ in range(20):
        Zs = rng.permutation(Z.ravel()).reshape(Z.shape)
        f, _ = T.window_features(Zs, C.PROTO, None, K)
        sh.append(f["lo_h0_betti@0.25"])
    print("Betti-0@0.25  real vacuum window = %d | shuffled mean = %.1f" % (freal["lo_h0_betti@0.25"], np.mean(sh)))
    assert freal["lo_h0_betti@0.25"] == 1 and np.mean(sh) > 5
    print("PASS shuffled-cell null (topology measures contiguity, not just depth distribution)")


if __name__ == "__main__":
    test_detects_vacuum_and_controls()
    test_null_shuffle()
    print("ALL TDA TESTS PASSED")
