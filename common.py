from __future__ import annotations
import json, re, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import polars as pl
import config as C


def date_of(p) -> str:
    return re.search(r"(\d{4}-\d{2}-\d{2})", Path(p).name).group(1)


def day_start_ms(day: str) -> int:
    import datetime as dt
    d = dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc)
    return int(d.timestamp() * 1000)


def file_ready(p: Path, settle_s: float = 30.0) -> bool:
    """True if the parquet is complete (footer readable) and has not been modified recently."""
    try:
        if not p.exists() or time.time() - p.stat().st_mtime < settle_s:
            return False
        pq.ParquetFile(p).metadata
        return True
    except Exception:
        return False


def sample_indices(valid: np.ndarray, window: int, stride: int) -> np.ndarray:
    """Grid indices t where the whole window [t-window+1, t] is valid. Shared by ALL feature
    builders so baseline / TDA / target rows line up on identical timestamps."""
    n = len(valid)
    if n < window:
        return np.zeros(0, np.int64)
    ok = np.convolve(valid.astype(np.int32), np.ones(window, np.int32), "valid") == window
    t = np.nonzero(ok)[0] + window - 1
    return t[(t % stride) == 0]


def load_panel(path, columns=None) -> dict:
    if columns is None:
        t = pq.read_table(path)
    else:
        with pq.ParquetFile(path) as pf:
            t = pf.read(columns=columns, use_threads=False)
    P = {c: t[c].to_numpy(zero_copy_only=False) for c in t.column_names if c != "depth"}
    d = t["depth"]
    K2 = d.type.list_size
    flat = d.chunk(0) if d.num_chunks == 1 else d.combine_chunks()
    P["depth"] = np.asarray(flat.values.slice(flat.offset * K2, len(flat) * K2)).reshape(-1, K2)
    md = t.schema.metadata or {}
    P["meta"] = {k.decode(): v.decode() for k, v in md.items()}
    return P


def profile_order(depth: np.ndarray) -> np.ndarray:
    """(n, 2K) stored [bid near->far | ask near->far]  ->  [far bid ... near bid | near ask ... far ask]."""
    K = depth.shape[1] // 2
    return np.concatenate([depth[:, :K][:, ::-1], depth[:, K:]], axis=1)


def read_manifest(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


# ----------------------------------------------------------------------------- dtype normalisation
# Provider files may store numbers as strings (price/quantity/ids). Normalise ONCE, right after reading.
_BOOK_INT = ("event_time", "first_update_id", "final_update_id", "prev_final_update_id", "last_update_id")
_TRADE_INT = ("event_time", "trade_time", "trade_id")


def _cast_checked(df: pl.DataFrame, col: str, dtype) -> pl.Expr:
    before = df[col].null_count()
    after = df.select(pl.col(col).cast(dtype, strict=False).null_count()).item()
    if after > before:
        bad = df.filter(pl.col(col).cast(dtype, strict=False).is_null() & pl.col(col).is_not_null())[col].head(3).to_list()
        raise ValueError(f"column '{col}': {after - before} values cannot be parsed as {dtype}, e.g. {bad}")
    return pl.col(col).cast(dtype, strict=False)


def normalize_book(df: pl.DataFrame) -> pl.DataFrame:
    ex = [_cast_checked(df, c, pl.Float64) for c in ("price", "quantity") if c in df.columns]
    ex += [_cast_checked(df, c, pl.Int64) for c in _BOOK_INT if c in df.columns]
    ex += [pl.col("side").cast(pl.String).str.strip_chars().str.to_lowercase(),
           pl.col("event_type").cast(pl.String).str.strip_chars().str.to_lowercase()]
    return df.with_columns(ex)


def normalize_trades(df: pl.DataFrame) -> pl.DataFrame:
    ex = [_cast_checked(df, c, pl.Float64) for c in ("price", "quantity") if c in df.columns]
    ex += [_cast_checked(df, c, pl.Int64) for c in _TRADE_INT if c in df.columns]
    if df.schema["is_buyer_maker"] == pl.Boolean:
        ex.append(pl.col("is_buyer_maker"))
    elif df.schema["is_buyer_maker"] == pl.String:
        ex.append(pl.col("is_buyer_maker").str.strip_chars().str.to_lowercase().is_in(["true", "1", "t"]).alias("is_buyer_maker"))
    else:
        ex.append(pl.col("is_buyer_maker").cast(pl.Boolean))
    trades = df.with_columns(ex)
    if {"price", "quantity"}.issubset(trades.columns):
        empty = (pl.col("price") == 0) & (pl.col("quantity") == 0)
        trades = trades.filter(~empty.fill_null(False))
    return trades


def latest_manifest(path: Path) -> dict:
    """date -> newest manifest entry with status ok. Older/legacy lines (missing newer fields) are tolerated by callers via .get()."""
    out = {}
    for m in read_manifest(path):
        if m.get("status") == "ok" and "date" in m:
            out[m["date"]] = m
    return out


def quarantine_path(inst: str) -> Path:
    return C.WORK / inst / "quarantine.json"


def load_quarantine(inst: str) -> set:
    """Days excluded from every downstream analysis because the data-quality gates failed (see health.py)."""
    p = quarantine_path(inst)
    try:
        return set(json.loads(p.read_text()).get("days", [])) if p.exists() else set()
    except Exception:
        return set()


def pool(workers: int):
    """Process pool using 'spawn' on every OS: forking after polars/pyarrow have started threads can deadlock (Linux/macOS)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    return ProcessPoolExecutor(max(1, int(workers)), mp_context=mp.get_context("spawn"))


def snapshot_row_groups(path) -> list | None:
    """Row groups of an order-book parquet that MAY contain 'snapshot' rows, from the event_type column statistics only
    (no data is read, so this is instant even for 140M-row files).  [] = certainly none;  None = statistics unavailable."""
    try:
        pf = pq.ParquetFile(path)
        names = pf.schema_arrow.names
        if "event_type" not in names:
            return None
        j = names.index("event_type")
        hits = []
        for i in range(pf.metadata.num_row_groups):
            st = pf.metadata.row_group(i).column(j).statistics
            if st is None or not st.has_min_max:
                return None
            mn = st.min.decode() if isinstance(st.min, bytes) else str(st.min)
            mx = st.max.decode() if isinstance(st.max, bytes) else str(st.max)
            if mn.strip().lower() <= "snapshot" <= mx.strip().lower():
                hits.append(i)
        return hits
    except Exception:
        return None


def snapshot_presence(path):
    """True / False / None(unknown): can this order-book file contain snapshot rows?"""
    r = snapshot_row_groups(path)
    return None if r is None else len(r) > 0


def first_snapshot_row_group(path):
    """EXACT: index of the first row group that really contains 'snapshot' rows (None if the file has none).
    Uses the statistics only as a hint to skip row groups, then verifies by reading just the event_type column."""
    import pyarrow as pa, pyarrow.compute as pc
    try:
        pf = pq.ParquetFile(path)
        if "event_type" not in pf.schema_arrow.names:
            return None
        hint = snapshot_row_groups(path)
        order = hint if hint is not None else range(pf.metadata.num_row_groups)
        for i in order:
            col = pf.read_row_group(i, columns=["event_type"]).column(0)
            ev = pc.utf8_lower(pc.utf8_trim_whitespace(pc.cast(col, pa.string())))
            if pc.any(pc.equal(ev, "snapshot")).as_py():
                return i
    except Exception:
        return None
    return None


def snapshot_scan(path) -> dict:
    """Exact picture of where snapshots sit in one order-book file (reads only event_type / last_update_id)."""
    import pyarrow as pa, pyarrow.compute as pc
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    nrg = pf.metadata.num_row_groups
    out = dict(rows=pf.metadata.num_rows, row_groups=nrg, stats=snapshot_row_groups(path) is not None, snapshot_rows=0, n_snapshots=0,
               first_snapshot_row_group=None, first_snapshot_row=None)
    if "event_type" not in names:
        out["verdict"] = "NO event_type COLUMN"; return out
    hint = snapshot_row_groups(path)
    order = hint if hint is not None else range(nrg)
    offsets = np.concatenate([[0], np.cumsum([pf.metadata.row_group(i).num_rows for i in range(nrg)])])
    ids = set()
    for i in order:
        t = pf.read_row_group(i, columns=["event_type"] + (["last_update_id"] if "last_update_id" in names else []))
        ev = pc.utf8_lower(pc.utf8_trim_whitespace(pc.cast(t.column("event_type"), pa.string())))
        m = pc.equal(ev, "snapshot")
        k = pc.sum(pc.cast(m, pa.int64())).as_py() or 0
        if k:
            out["snapshot_rows"] += k
            if out["first_snapshot_row_group"] is None:
                out["first_snapshot_row_group"] = i
                out["first_snapshot_row"] = int(offsets[i] + pc.index(m, True).as_py())
            if "last_update_id" in names:
                ids.update(pc.unique(pc.filter(t.column("last_update_id"), m)).to_pylist())
    out["n_snapshots"] = len(ids)
    if out["snapshot_rows"] == 0:
        out["verdict"] = "NO SNAPSHOT (cannot rebuild the book)"
    elif out["first_snapshot_row"] > 0.02 * max(out["rows"], 1):
        out["verdict"] = f"LATE SNAPSHOT ({out['first_snapshot_row'] / out['rows']:.0%} into the file): book unknown before it - repair with make_snapshot_from_previous_day.py"
    elif out["first_snapshot_row"] > 0:
        out["verdict"] = "OK, snapshot is not the first row (handled automatically)"
    else:
        out["verdict"] = "OK"
    return out


def first_snapshot_time_ms(path):
    """event_time (ms) of the first snapshot row in the file, or None (reads one row group, only two columns)."""
    import pyarrow as pa, pyarrow.compute as pc
    rg = first_snapshot_row_group(path)
    if rg is None:
        return None
    pf = pq.ParquetFile(path)
    t = pf.read_row_group(rg, columns=["event_type", "event_time"])
    ev = pc.utf8_lower(pc.utf8_trim_whitespace(pc.cast(t.column("event_type"), pa.string())))
    m = pc.equal(ev, "snapshot")
    i = pc.index(m, True).as_py()
    return int(pc.cast(t.column("event_time"), pa.int64())[i].as_py())
