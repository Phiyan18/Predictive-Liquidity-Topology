#!/usr/bin/env python3
"""
Resumable BTCUSDT (Binance USD-M futures) order book + trades downloader
for the cryptohftdata free tier.

    pip install cryptohftdata pyarrow tqdm
    export CHD_API_KEY="your_free_key"
    python download_btcusdt.py

Resume: just run it again. One parquet file is written per day per data type,
atomically (tmp file -> rename), so anything already on disk is skipped and
an interrupted run (Ctrl+C, crash, network drop) never leaves a half-written file.

Test first with one day:   CHD_DAYS=1 python download_btcusdt.py
"""
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import cryptohftdata as chd
import pyarrow.parquet as pq
from tqdm import tqdm


#BTC spot, perp, quarterly future
# ----------------------------- config ---------------------------------------
API_KEY = os.environ.get("CHD_API_KEY", "#Your API Key")
SYMBOL = "BTCUSDT"
EXCHANGE = chd.exchanges.BINANCE_SPOT
END_DATE = date(2026, 8, 22)                    # fixed so resuming is deterministic
N_DAYS = int(os.environ.get("CHD_DAYS", 2))    # window = END_DATE-199d .. END_DATE
OUT_DIR = Path(os.environ.get("CHD_OUT", "data/binance_spot")) / SYMBOL
KINDS = ("trades", "orderbook")                  # download order within each day
MAX_RETRIES = 4
BACKOFF_S = 5          # 5s, 10s, 20s, 40s between retries
PAUSE_S = 0.5          # small pause between requests to be gentle on the API
# -----------------------------------------------------------------------------

START_DATE = END_DATE - timedelta(days=N_DAYS - 1)


def parquet_path(kind: str, d: date) -> Path:
    return OUT_DIR / kind / f"{d.isoformat()}.parquet"


def empty_marker(kind: str, d: date) -> Path:
    return OUT_DIR / kind / f"{d.isoformat()}.empty"


def is_done(kind: str, d: date) -> bool:
    """Done = valid parquet on disk, or a marker saying the API returned no rows."""
    if empty_marker(kind, d).exists():
        return True
    p = parquet_path(kind, d)
    if not p.exists():
        return False
    try:
        pq.ParquetFile(p).metadata  # cheap footer read; raises if file is corrupt
        return True
    except Exception:
        p.unlink(missing_ok=True)
        return False


def download_one(client, kind: str, d: date):
    """Download one day of one data type. Returns (status, n_rows, size_mb)."""
    fn = client.get_orderbook if kind == "orderbook" else client.get_trades
    day = d.isoformat()

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            df = fn(symbol=SYMBOL, exchange=EXCHANGE, start_date=day, end_date=day)
            break
        except Exception as e:  # network error, rate limit, server error...
            if attempt == MAX_RETRIES:
                raise
            wait = BACKOFF_S * 2 ** (attempt - 1)
            tqdm.write(f"  ! {day} {kind}: {type(e).__name__}: {e} "
                       f"(retry {attempt}/{MAX_RETRIES - 1} in {wait}s)")
            time.sleep(wait)

    p = parquet_path(kind, d)
    p.parent.mkdir(parents=True, exist_ok=True)

    if df is None or len(df) == 0:
        empty_marker(kind, d).touch()
        return "empty", 0, 0.0

    tmp = p.with_name(p.name + ".tmp")
    df.to_parquet(tmp)           # needs pyarrow
    os.replace(tmp, p)           # atomic: file only appears once fully written
    n_rows = len(df)
    del df
    return "ok", n_rows, p.stat().st_size / 1e6


def main():
    if API_KEY == "YOUR_FREE_KEY":
        sys.exit("Set your key:  export CHD_API_KEY=...")

    for kind in KINDS:
        (OUT_DIR / kind).mkdir(parents=True, exist_ok=True)
    for stale in OUT_DIR.rglob("*.tmp"):   # leftovers from a killed run
        stale.unlink(missing_ok=True)

    days = [START_DATE + timedelta(days=i) for i in range(N_DAYS)]
    tasks = [(d, k) for d in days for k in KINDS]
    todo = [(d, k) for d, k in tasks if not is_done(k, d)]
    already = len(tasks) - len(todo)

    print(f"{SYMBOL} {START_DATE} -> {END_DATE} ({N_DAYS} days, {len(tasks)} files)")
    print(f"Already on disk: {already}   To download: {len(todo)}   Output: {OUT_DIR.resolve()}")
    if not todo:
        print("Nothing to do - dataset complete.")
        return

    client = chd.CryptoHFTDataClient(api_key=API_KEY)
    failed, n_ok, n_empty = [], 0, 0
    bar = tqdm(total=len(tasks), initial=already, unit="file", dynamic_ncols=True)

    try:
        for d, kind in todo:
            bar.set_description(f"{d} {kind:<9}")
            try:
                status, rows, mb = download_one(client, kind, d)
            except Exception as e:
                failed.append((d, kind))
                tqdm.write(f"  x {d} {kind} FAILED: {type(e).__name__}: {e}")
                bar.set_postfix(failed=len(failed))
                continue
            if status == "ok":
                n_ok += 1
                bar.set_postfix(last=f"{rows:,} rows/{mb:.0f}MB", failed=len(failed))
            else:
                n_empty += 1
                tqdm.write(f"  - {d} {kind}: API returned no rows (marked empty)")
            bar.update(1)
            time.sleep(PAUSE_S)
    except KeyboardInterrupt:
        bar.close()
        print("\nInterrupted. Progress is saved - re-run the script to resume.")
        sys.exit(130)

    bar.close()
    total_gb = sum(f.stat().st_size for f in OUT_DIR.rglob("*.parquet")) / 1e9
    print(f"\nDownloaded {n_ok}, empty {n_empty}, failed {len(failed)}. "
          f"Dataset on disk: {total_gb:.2f} GB")
    if failed:
        print("Failed (re-run the script to retry just these):")
        for d, k in failed:
            print(f"  {d} {k}")
    if n_empty:
        print("Days marked empty won't be retried; delete the matching *.empty file to retry one.")


if __name__ == "__main__":
    main()
