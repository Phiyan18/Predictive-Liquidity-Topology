"""
Central configuration. EVERY other file imports from here.
Edit the INSTRUMENTS paths / date range once; freeze PROTOCOL before looking at results
(copy the values into pre_registration.md and commit it).
"""
from __future__ import annotations
import datetime as dt
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "Data"          # Data/<exchange_folder>/<SYMBOL>/orderbook|trades/YYYY-MM-DD.parquet
WORK = ROOT / "work"               # all derived outputs (panels, features, reports)
REPORTS = ROOT / "reports"


@dataclass(frozen=True)
class Instrument:
    name: str          # short key used in CLI and folder names
    folder: str        # relative to DATA_ROOT, e.g. "binance_futures/BTCUSDT"
    tick: float        # minimum price increment
    chain_mode: str    # "futures": prev_final_update_id == previous final_update_id
                       # "spot":    first_update_id      == previous final_update_id + 1


# ---- EDIT ME: add spot / second instrument when you download them ------------------------
INSTRUMENTS = {
    "fut":  Instrument("fut",  "binance_futures/BTCUSDT", 0.1,  "futures"),
    "spot": Instrument("spot", "binance_spot/BTCUSDT",    0.01, "spot"),     # confirm folder + tick
    # "perp2": Instrument("perp2", "binance_coinm/BTCUSD_PERP", 0.1, "futures"),
}
PRIMARY = "fut"

# values detected/confirmed by `run_all.py --auto-config` (tick size, update-ID chain rule) are stored here so that
# worker processes pick them up too
import json as _json
_ov = WORK / "instrument_overrides.json"
if _ov.exists():
    try:
        for _k, _v in _json.loads(_ov.read_text()).items():
            if _k in INSTRUMENTS:
                _i = INSTRUMENTS[_k]
                INSTRUMENTS[_k] = Instrument(_i.name, _i.folder, float(_v.get("tick", _i.tick)), str(_v.get("chain_mode", _i.chain_mode)))
    except Exception:
        pass

# ---- the 100-day window you are downloading (edit to match) ------------------------------
LAST_DAY = "2026-09-04"
N_DAYS = 60
SPLIT_FRACTIONS = (0.60, 0.20, 0.20)   # dev / validation / LOCKED test (chronological)


@dataclass(frozen=True)
class Protocol:
    """Frozen research protocol. Changing any value after seeing results = a new 'trial'."""
    grid_ms: int = 100             # common time grid
    n_bins: int = 20               # price bins per side
    bin_bps: float = 2.5           # bin width (bps of mid) -> +-50 bps coverage
    n_levels: int = 5              # top-of-book levels tracked (multi-level OFI)
    window: int = 50               # TDA window (steps) = 5 s
    stride: int = 10               # sample every 10 steps = 1 s
    bar_thr: float = 0.10          # min persistence for "n_bars"
    betti_levels: tuple = (0.25, 0.5, 1.0)
    horizons: tuple = (1, 5, 10, 50)   # forward horizons in steps (100ms, 500ms, 1s, 5s)
    embargo_steps: int = 120       # purge/embargo between train and test (>= window + max horizon)
    big_move_q: float = 0.95       # label: |fwd return| above this train quantile


PROTO = Protocol()


# ---------------------------------------------------------------------------------------
def all_days() -> list[str]:
    end = dt.date.fromisoformat(LAST_DAY)
    return [(end - dt.timedelta(days=N_DAYS - 1 - i)).isoformat() for i in range(N_DAYS)]


# manual override, e.g. {"2026-10-14": "dev"}.  Use sparingly: every day you move OUT of "test" is a day you
# have looked at, so it can no longer be part of the final locked evaluation.
SPLIT_OVERRIDE: dict = {}


def split_of(day: str) -> str:
    if day in SPLIT_OVERRIDE:
        return SPLIT_OVERRIDE[day]
    days = all_days()
    if day not in days:
        return "outside"
    i = days.index(day)
    n_dev = int(round(SPLIT_FRACTIONS[0] * N_DAYS))
    n_val = int(round(SPLIT_FRACTIONS[1] * N_DAYS))
    return "dev" if i < n_dev else ("val" if i < n_dev + n_val else "test")


def raw_path(inst: str, kind: str, day: str) -> Path:
    return DATA_ROOT / INSTRUMENTS[inst].folder / kind / f"{day}.parquet"


def work_dir(inst: str, stage: str) -> Path:
    p = WORK / inst / stage
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---- data-quality gates (used by health.day_quality, run_pipeline status/oneday and audit_data.py) ---------------------------
# FAIL = the day is quarantined (excluded from every analysis); WARN = kept, flagged.
# trade_in_book is measured with a +-200 ms / $1 tolerance where available (exchange streams are batched, so a strict same-step
# comparison under-reports); the strict number is still stored in the manifest as trade_in_book.
GATES = dict(
    trade_in_book_fail=0.85, trade_in_book_warn=0.95,
    valid_frac_fail=0.15, valid_frac_warn=0.50,
    crossed_frac_fail=0.001,                 # share of the day's grid steps with a crossed book while the book is believed valid
    snaps_bad_fail_frac=0.20, snaps_bad_fail_min=3,
    gaps_warn=200,
)
