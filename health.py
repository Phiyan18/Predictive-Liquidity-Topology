"""
health.py - is the machine, the configuration and the DATA fit for the research?

  preflight()            packages, numba, RAM, disk, CPU, config window / splits, raw-file inventory (both venues)
  probe_instrument()     opens one real day per venue: schema, dtypes, snapshot, tick size, update-ID chain rule, trades
  day_quality()          per-day table from the panel manifests with a PASS / WARN / FAIL verdict and the reason
  write_quarantine()     days that FAIL are excluded from every downstream analysis (work/<inst>/quarantine.json)
Statuses: OK / WARN (look at it, analysis continues) / FAIL (blocks, or the day is quarantined).
"""
from __future__ import annotations
import importlib, json, os, platform, shutil, sys, time
from pathlib import Path
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import config as C
import common as U

OK, WARN, FAIL = "OK", "WARN", "FAIL"
PKGS = ["numpy", "polars", "pyarrow", "numba", "scipy", "sklearn", "lightgbm", "gudhi", "statsmodels", "matplotlib"]


def _row(check, status, value, note=""):
    return dict(check=check, status=status, value=str(value), note=note)


def _ram_gb():
    try:
        import psutil
        v = psutil.virtual_memory()
        return v.total / 1e9, v.available / 1e9
    except Exception:
        pass
    try:                                                   # Windows without psutil
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("m", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                        ("tpf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
        s = MS(); s.l = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.tp / 1e9, s.ap / 1e9
    except Exception:
        pass
    try:
        pages, av = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_AVPHYS_PAGES"); ps = os.sysconf("SC_PAGE_SIZE")
        return pages * ps / 1e9, av * ps / 1e9
    except Exception:
        return None, None


def raw_days(inst: str) -> dict:
    """{date: {'ob': Path|None, 'tr': Path|None}} for every date that has at least one file."""
    ins = C.INSTRUMENTS[inst]
    out = {}
    for kind, key in (("orderbook", "ob"), ("trades", "tr")):
        d = C.DATA_ROOT / ins.folder / kind
        if d.exists():
            for p in d.glob("*.parquet"):
                try:
                    out.setdefault(U.date_of(p), {"ob": None, "tr": None})[key] = p
                except AttributeError:
                    out.setdefault("BADNAME:" + p.name, {"ob": None, "tr": None})[key] = p
    return out


def preflight(insts: list[str], est_days: int | None = None) -> list[dict]:
    rows = []
    v = sys.version_info
    rows.append(_row("python", OK if v >= (3, 10) else FAIL, platform.python_version(), "" if v >= (3, 10) else "need Python >= 3.10"))
    for p in PKGS:
        try:
            m = importlib.import_module(p)
            rows.append(_row(f"package {p}", OK, getattr(m, "__version__", "?")))
        except Exception as e:
            rows.append(_row(f"package {p}", FAIL, "missing", f"pip install {'scikit-learn' if p == 'sklearn' else p}"))
    try:
        from numba import njit

        @njit
        def _f(x):
            return x * 2
        ok = _f(21) == 42
        rows.append(_row("numba JIT compile", OK if ok else FAIL, "works" if ok else "broken"))
    except Exception as e:
        rows.append(_row("numba JIT compile", FAIL, "error", str(e)[:100]))
    rows.append(_row("CPU threads", OK, os.cpu_count()))
    tot, av = _ram_gb()
    if tot is None:
        rows.append(_row("RAM", WARN, "unknown", "pip install psutil to check; each raw day needs ~5-10 GB"))
    else:
        st = OK if av >= 10 else WARN if av >= 4 else FAIL
        rows.append(_row("RAM available / total (GB)", st, f"{av:.1f} / {tot:.1f}", "" if st == OK else "close other apps; raw days need ~5-10 GB each (panel stage runs one day at a time)"))
    n_days = est_days or sum(len(raw_days(i)) for i in insts)
    for label, path in (("disk free for work/ (GB)", C.WORK), ("disk free for Data/ (GB)", C.DATA_ROOT)):
        p = path if path.exists() else path.parent
        try:
            free = shutil.disk_usage(p).free / 1e9
            need = 0.5 * n_days
            rows.append(_row(label, OK if free > need * 1.5 else WARN if free > need else FAIL, f"{free:.0f}", f"derived data needs roughly {need:.0f} GB for {n_days} venue-days"))
        except Exception:
            rows.append(_row(label, WARN, "unknown"))
    today = time.strftime("%Y-%m-%d")
    rows.append(_row("config window", OK if C.LAST_DAY <= today else WARN, f"{C.all_days()[0]} .. {C.all_days()[-1]} ({C.N_DAYS} d)",
                     "" if C.LAST_DAY <= today else "LAST_DAY is in the future"))
    every = sorted({d for i in insts for d, v in raw_days(i).items() if v["ob"] and v["tr"] and not d.startswith("BADNAME")})
    if every:
        n_cal = (np.datetime64(every[-1]) - np.datetime64(every[0])).astype(int) + 1
        rows.append(_row("calendar span of ALL downloaded days", OK, f"{every[0]} .. {every[-1]} ({n_cal} calendar days)",
                         f"to cover them all set in config.py:  LAST_DAY = \"{every[-1]}\"   N_DAYS = {n_cal}"))
    for inst in insts:
        ins = C.INSTRUMENTS[inst]
        base = C.DATA_ROOT / ins.folder
        if not base.exists():
            rows.append(_row(f"[{inst}] data folder", FAIL, str(base), "folder missing - check config.INSTRUMENTS")); continue
        rd = raw_days(inst)
        bad = [k for k in rd if k.startswith("BADNAME")]
        both = [d for d, v in rd.items() if v["ob"] and v["tr"]]
        half = [d for d, v in rd.items() if not (v["ob"] and v["tr"]) and not d.startswith("BADNAME")]
        incomplete = [d for d in both if not (U.file_ready(rd[d]["ob"], 0) and U.file_ready(rd[d]["tr"], 0))]
        rows.append(_row(f"[{inst}] days with orderbook + trades", OK if both else FAIL, len(both), f"{C.INSTRUMENTS[inst].folder}"))
        if half:
            rows.append(_row(f"[{inst}] days with only one file", WARN, len(half), ", ".join(sorted(half)[:6])))
        if bad:
            rows.append(_row(f"[{inst}] files not named YYYY-MM-DD.parquet", FAIL, len(bad), ", ".join(bad[:4])))
        nosnap = [d for d in sorted(both) if U.snapshot_presence(rd[d]["ob"]) is False]
        if nosnap:
            rows.append(_row(f"[{inst}] days whose order-book file has NO snapshot rows", FAIL if len(nosnap) == len(both) else WARN, f"{len(nosnap)} of {len(both)}",
                             "cannot be rebuilt (no starting state); they will be skipped and quarantined: " + ", ".join(nosnap[:6]) + (" ..." if len(nosnap) > 6 else "")))
        if incomplete:
            rows.append(_row(f"[{inst}] unreadable / incomplete parquet", FAIL, len(incomplete), ", ".join(sorted(incomplete)[:6]) + " (still downloading or corrupt)"))
        if both:
            sizes = np.array([rd[d]["ob"].stat().st_size for d in sorted(both)], float)
            med = np.median(sizes)
            small = [d for d, s in zip(sorted(both), sizes) if s < 0.4 * med]
            if small:
                rows.append(_row(f"[{inst}] unusually small orderbook files", WARN, len(small), "possible partial days: " + ", ".join(small[:6])))
            ds = sorted(both)
            rows.append(_row(f"[{inst}] date range", OK, f"{ds[0]} .. {ds[-1]}"))
            allw = set(C.all_days())
            outside = [d for d in ds if d not in allw]
            if outside:
                rows.append(_row(f"[{inst}] days outside config window", WARN, len(outside), "labelled 'outside' (treated like dev): " + (f"set LAST_DAY = \"{every[-1]}\" and N_DAYS = {n_cal} in config.py" if every else "fix LAST_DAY/N_DAYS")))
            sp = {k: sum(1 for d in ds if C.split_of(d) == k) for k in ("dev", "val", "test", "outside")}
            rows.append(_row(f"[{inst}] days per split dev/val/test", OK if sp["dev"] >= 10 and sp["val"] >= 3 else WARN, f"{sp['dev']}/{sp['val']}/{sp['test']}",
                             "" if sp["dev"] >= 10 and sp["val"] >= 3 else "few dev/val days: results will be weak; check LAST_DAY so downloaded days fall in dev/val"))
            gaps = [(ds[i], ds[i + 1]) for i in range(len(ds) - 1) if (np.datetime64(ds[i + 1]) - np.datetime64(ds[i])).astype(int) > 1]
            if gaps:
                rows.append(_row(f"[{inst}] missing calendar days inside the range", WARN, len(gaps), "e.g. " + ", ".join(f"{a}->{b}" for a, b in gaps[:3])))
    if len(insts) >= 2:
        sets = [set(d for d, v in raw_days(i).items() if v["ob"] and v["tr"]) for i in insts]
        common = sorted(set.intersection(*sets))
        rows.append(_row("days available in ALL venues (cross-venue analysis)", OK if len(common) >= 10 else WARN, len(common),
                         (f"{common[0]} .. {common[-1]}" if common else "no overlap") + ("" if len(common) >= 10 else " - cross-venue needs more overlapping days")))
    return rows


# ------------------------------------------------------------------------------------------------ schema probe
BOOK_REQ = ["event_time", "event_type", "final_update_id", "side", "price", "quantity"]
BOOK_OPT = ["first_update_id", "prev_final_update_id", "last_update_id", "received_time"]
TRADE_REQ = ["trade_time", "price", "quantity", "is_buyer_maker"]


def _num(col, dtype):
    return pc.cast(col, dtype).fill_null(-1 if pa.types.is_integer(dtype) else 0).to_numpy(zero_copy_only=False)


def _lower(col):
    return pc.utf8_lower(pc.utf8_trim_whitespace(pc.cast(col, pa.string())))


def probe_instrument(inst: str, day: str | None = None, batches: int = 3, batch_rows: int = 400_000) -> tuple[list[dict], dict]:
    """Read the first batches of ONE real day and verify every assumption the pipeline makes about this venue."""
    ins = C.INSTRUMENTS[inst]
    rows, rec = [], {}
    rd = {d: v for d, v in raw_days(inst).items() if v["ob"] and v["tr"] and not d.startswith("BADNAME")}
    if not rd:
        return [_row(f"[{inst}] probe", FAIL, "no day", "no orderbook+trades pair found")], rec
    if day not in rd:
        cands = [d for d in sorted(rd) if U.snapshot_presence(rd[d]["ob"]) is not False]
        rows.append(_row(f"[{inst}] days whose file can contain snapshots (parquet statistics)", OK if cands else FAIL, f"{len(cands)} of {len(rd)}",
                         "" if cands else "NO day has snapshot rows - the provider files cannot be used to rebuild the book"))
        if not cands:
            return rows, rec
        # exact verification, middle-out, at most 8 days (reads only the event_type column)
        mid = len(cands) // 2
        order = sorted(range(len(cands)), key=lambda i: abs(i - mid))[:8]
        day, checked = None, []
        for i in order:
            d = cands[i]
            rg = U.first_snapshot_row_group(rd[d]["ob"])
            checked.append((d, rg))
            if rg is not None:
                day = d; break
        if day is None:
            rows.append(_row(f"[{inst}] verified snapshot in a sampled day", FAIL, f"none of {len(checked)} sampled days",
                             "sampled: " + ", ".join(d for d, _ in checked) + ".  Run: python scan_snapshots.py --venues " + inst + "   (shows every day), then re-download the affected days"))
            return rows, rec
        rows.append(_row(f"[{inst}] verified snapshot in a sampled day", OK, f"{day} (after checking {len(checked)} day(s))",
                         ("days without a snapshot among those checked: " + ", ".join(d for d, r in checked if r is None)) if any(r is None for _, r in checked) else ""))
    bp, tp = rd[day]["ob"], rd[day]["tr"]
    rows.append(_row(f"[{inst}] probed day", OK, day, f"{bp.name} {bp.stat().st_size / 1e6:.0f} MB, {tp.name} {tp.stat().st_size / 1e6:.0f} MB"))
    pf = pq.ParquetFile(bp)
    names = pf.schema_arrow.names
    miss = [c for c in BOOK_REQ if c not in names]
    rows.append(_row(f"[{inst}] orderbook required columns", FAIL if miss else OK, "missing: " + ",".join(miss) if miss else "all present", f"columns: {names}"))
    opt_missing = [c for c in BOOK_OPT if c not in names]
    if opt_missing:
        st = WARN if ("first_update_id" in opt_missing or "final_update_id" in opt_missing) else OK
        rows.append(_row(f"[{inst}] optional columns absent", st, ",".join(opt_missing), "gap detection degraded" if st == WARN else "tolerated"))
    if miss:
        return rows, rec
    types = {f.name: str(f.type) for f in pf.schema_arrow}
    rows.append(_row(f"[{inst}] dtypes of price / quantity", OK, f"{types['price']} / {types['quantity']}", "text is converted automatically"))

    rg0 = U.first_snapshot_row_group(bp)
    kw = {"row_groups": list(range(rg0, pf.metadata.num_row_groups))} if rg0 is not None else {}
    if rg0 is not None:
        rows.append(_row(f"[{inst}] first snapshot located", OK, f"row group {rg0} of {pf.metadata.num_row_groups}", "file does not start with the snapshot" if rg0 > 0 else ""))
    else:
        rows.append(_row(f"[{inst}] first snapshot located", FAIL, "none in this file", f"{bp.name} has no snapshot rows; run: python scan_snapshots.py --venues {inst}"))
    ev, snap_prices, snap_side, snap_ids = {}, [], [], []
    msgs = {"fid": [], "pu": [], "fu": []}
    n_zero = n_upd = n_neg = 0
    carry = None
    first_upd_seen = False
    for bi, batch in enumerate(pf.iter_batches(batch_size=batch_rows, columns=[c for c in BOOK_REQ + BOOK_OPT if c in names], **kw)):
        evc = _lower(batch["event_type"])
        for k, v in zip(*[x.to_pylist() for x in pc.value_counts(evc).flatten()]):
            ev[k] = ev.get(k, 0) + v
        is_snap = pc.equal(evc, "snapshot").to_numpy(zero_copy_only=False)
        price = _num(batch["price"], pa.float64()); qty = _num(batch["quantity"], pa.float64())
        side_bid = pc.equal(_lower(batch["side"]), "bid").to_numpy(zero_copy_only=False)
        n_neg += int((qty < 0).sum())
        if is_snap.any():
            snap_prices.append(price[is_snap]); snap_side.append(side_bid[is_snap])
            snap_ids.append(_num(batch["last_update_id"], pa.int64())[is_snap] if "last_update_id" in names else np.zeros(int(is_snap.sum()), np.int64))
        ns = ~is_snap
        if ns.any():
            first_upd_seen = True
            fid = _num(batch["final_update_id"], pa.int64())[ns]
            pu = _num(batch["prev_final_update_id"], pa.int64())[ns] if "prev_final_update_id" in names else np.full(ns.sum(), -1)
            fu = _num(batch["first_update_id"], pa.int64())[ns] if "first_update_id" in names else np.full(ns.sum(), -1)
            n_upd += len(fid); n_zero += int((qty[ns] == 0).sum())
            start = np.ones(len(fid), bool); start[1:] = fid[1:] != fid[:-1]
            if carry is not None and fid[0] == carry:
                start[0] = False
            carry = int(fid[-1]); si = np.nonzero(start)[0]
            msgs["fid"].append(fid[si]); msgs["pu"].append(pu[si]); msgs["fu"].append(fu[si])
        if bi + 1 >= batches and first_upd_seen and snap_prices and not is_snap[-1]:
            break
        if bi >= 40 and rg0 is None and not snap_prices:                         # statistics unavailable and still no snapshot: stop scanning
            break
    rows.append(_row(f"[{inst}] event types", OK if "snapshot" in ev and len(ev) > 1 else FAIL, ev, "need both 'snapshot' and update rows"))
    if not snap_prices:
        rows.append(_row(f"[{inst}] snapshot", FAIL, "none", "no snapshot rows at the start of the file"))
        return rows, rec
    sp = np.concatenate(snap_prices); sb = np.concatenate(snap_side); sid = np.concatenate(snap_ids)
    first = sid == sid.min()                                   # the FIRST snapshot only (later ones have a different mid)
    sp, sb = sp[first], sb[first]
    bb, ba = (sp[sb].max() if sb.any() else np.nan), (sp[~sb].min() if (~sb).any() else np.nan)
    ok = np.isfinite(bb) and np.isfinite(ba) and bb < ba
    rows.append(_row(f"[{inst}] first snapshot", OK if ok else FAIL, f"{len(sp):,} rows; best bid {bb} / best ask {ba}", "crossed or one-sided book" if not ok else f"spread {ba - bb:.4f}"))
    if ok:
        near = np.sort(np.unique(sp[np.abs(sp - 0.5 * (bb + ba)) < 0.002 * 0.5 * (bb + ba)]))
        d = np.diff(near)
        tick_est = float(np.round(d[d > 1e-9].min(), 8)) if (d > 1e-9).any() else None
        if tick_est:
            same = abs(tick_est - ins.tick) < 1e-9 or abs(tick_est / ins.tick - round(tick_est / ins.tick)) < 1e-6
            rows.append(_row(f"[{inst}] tick size", OK if abs(tick_est - ins.tick) < 1e-9 else WARN if same else FAIL, f"observed {tick_est} vs config {ins.tick}",
                             "" if abs(tick_est - ins.tick) < 1e-9 else "observed spacing differs: if it is SMALLER than config, set the smaller value in config.INSTRUMENTS"))
            rec["tick"] = tick_est
        integral = float(np.mean(np.abs(sp / ins.tick - np.rint(sp / ins.tick)) < 1e-6))
        rows.append(_row(f"[{inst}] prices on the configured tick grid", OK if integral > 0.999 else FAIL, f"{100 * integral:.2f}%", "if < 99.9% the tick in config.py is wrong" if integral <= 0.999 else ""))
    rows.append(_row(f"[{inst}] zero-quantity updates (level removal)", OK if n_zero else WARN, f"{100 * n_zero / max(n_upd, 1):.1f}% of {n_upd:,} sampled update rows", "" if n_zero else "removal semantics unclear"))
    rows.append(_row(f"[{inst}] negative quantities", OK if n_neg == 0 else FAIL, n_neg))
    if msgs["fid"]:
        f_ = np.concatenate(msgs["fid"]); p_ = np.concatenate(msgs["pu"]); u_ = np.concatenate(msgs["fu"])
        prev = f_[:-1]
        has_pu, has_fu = (p_[1:] >= 0).any(), (u_[1:] >= 0).any()
        r_fut = float(np.mean(p_[1:] != prev)) if has_pu else np.nan
        r_spot = float(np.mean(u_[1:] != prev + 1)) if has_fu else np.nan
        rows.append(_row(f"[{inst}] update-ID chain breaks  futures-rule / spot-rule", OK, f"{r_fut:.4f} / {r_spot:.4f}", f"configured chain_mode = '{ins.chain_mode}'"))
        cand = {"futures": r_fut, "spot": r_spot}
        best = min((k for k in cand if np.isfinite(cand[k])), key=lambda k: (round(cand[k], 9), k != ins.chain_mode), default=None)
        if best:
            rec["chain_mode"] = best
            cfg_rate = cand.get(ins.chain_mode, np.nan)
            if not np.isfinite(cfg_rate):
                rows.append(_row(f"[{inst}] configured chain rule usable", FAIL, ins.chain_mode, f"the columns it needs are absent; suggested '{best}'"))
            elif cfg_rate > 0.05 and cand[best] < 0.01:
                rows.append(_row(f"[{inst}] chain rule matches the data", FAIL, f"configured '{ins.chain_mode}' breaks {cfg_rate:.1%}", f"set chain_mode='{best}' in config.INSTRUMENTS (breaks only {cand[best]:.2%})"))
            elif cfg_rate > 0.02:
                rows.append(_row(f"[{inst}] chain rule matches the data", WARN, f"{cfg_rate:.2%} breaks in the sample", "real gaps are normal; many gaps will invalidate much of the day"))
            else:
                rows.append(_row(f"[{inst}] chain rule matches the data", OK, f"'{ins.chain_mode}' breaks {cfg_rate:.3%}"))
    # trades
    tf = pq.ParquetFile(tp)
    tnames = tf.schema_arrow.names
    miss = [c for c in TRADE_REQ if c not in tnames]
    rows.append(_row(f"[{inst}] trades required columns", FAIL if miss else OK, "missing: " + ",".join(miss) if miss else "all present", f"columns: {tnames}"))
    if not miss:
        t = next(tf.iter_batches(batch_size=300_000, columns=[c for c in TRADE_REQ + ["trade_id"] if c in tnames]))
        px = _num(t["price"], pa.float64()); q = _num(t["quantity"], pa.float64())
        ibm = t["is_buyer_maker"]
        ibm = (pc.equal(_lower(ibm), "true") if not pa.types.is_boolean(ibm.type) else ibm).to_numpy(zero_copy_only=False)
        mid = 0.5 * (bb + ba) if ok else np.nanmedian(px)
        rows.append(_row(f"[{inst}] trade prices near the book", OK if np.mean(np.abs(px / mid - 1) < 0.05) > 0.99 else FAIL, f"{100 * np.mean(np.abs(px / mid - 1) < 0.05):.2f}% within 5% of the snapshot mid"))
        rows.append(_row(f"[{inst}] aggressor flag (is_buyer_maker true share)", OK if 0.2 < ibm.mean() < 0.8 else WARN, f"{ibm.mean():.3f}", "true = SELLER aggressor"))
        if "trade_id" in tnames:
            tid = _num(t["trade_id"], pa.int64()); gaps = int((np.diff(tid) != 1).sum())
            rows.append(_row(f"[{inst}] trade_id continuity", OK if gaps == 0 else WARN, f"{gaps} gaps in {len(tid):,} trades"))
    return rows, rec


# ------------------------------------------------------------------------------------------------ per-day quality
def day_quality(inst: str) -> pl.DataFrame:
    mf = U.latest_manifest(C.work_dir(inst, "panel") / "manifest.jsonl")
    errs = {}
    for m in U.read_manifest(C.work_dir(inst, "panel") / "manifest.jsonl"):
        if m.get("status") == "error":
            errs[m["date"]] = m.get("error", "")
        elif m.get("status") == "ok":
            errs.pop(m.get("date"), None)
    rd = raw_days(inst)
    days = sorted(set(mf) | set(errs) | {d for d, v in rd.items() if v["ob"] and v["tr"]})
    out = []
    for d in days:
        m = mf.get(d)
        if m is None:
            ob = rd.get(d, {}).get("ob")
            if ob is not None and U.snapshot_presence(ob) is False:
                out.append(dict(day=d, split=C.split_of(d), verdict="FAIL", reason="order-book file has no snapshot rows (cannot rebuild the book)")); continue
            out.append(dict(day=d, split=C.split_of(d), verdict="FAIL" if d in errs else "PENDING", reason=errs.get(d, "not processed yet")[:90]))
            continue
        reasons, v = [], OK
        G = C.GATES
        legacy = "invalid_sec" not in m or "snaps_bad" not in m
        tib = m.get("trade_in_book_tol") if m.get("trade_in_book_tol") is not None else m.get("trade_in_book")
        vf, crossed = m.get("valid_frac") or 0, m.get("crossed") or 0
        n_steps = 86_400_000 / C.PROTO.grid_ms
        sb, sc = m.get("snaps_bad") or 0, m.get("snaps_checked") or 0
        if legacy:
            reasons.append("legacy manifest: rebuild with --force"); v = WARN
        if crossed / n_steps > G["crossed_frac_fail"]: reasons.append(f"{crossed} crossed-book steps ({crossed / n_steps:.3%} of the day)"); v = FAIL
        if tib is not None and tib < G["trade_in_book_fail"]: reasons.append(f"only {tib:.1%} of trades inside the book"); v = FAIL
        if vf < G["valid_frac_fail"]: reasons.append(f"valid fraction {vf:.2f}"); v = FAIL
        if sc and sb > max(G["snaps_bad_fail_min"], G["snaps_bad_fail_frac"] * sc): reasons.append(f"{sb}/{sc} snapshots disagree with the replay"); v = FAIL
        if v != FAIL:
            if vf < G["valid_frac_warn"]: reasons.append(f"valid fraction {vf:.2f}"); v = max(v, WARN, key=lambda x: (x == WARN))
            if tib is not None and tib < G["trade_in_book_warn"]: reasons.append(f"trades inside book {tib:.1%}"); v = WARN
            if sb: reasons.append(f"{sb} snapshot mismatches"); v = WARN
            if crossed: reasons.append(f"{crossed} crossed-book step(s)"); v = WARN
            if (m.get("n_gaps") or 0) > G["gaps_warn"]: reasons.append(f"{m.get('n_gaps')} update-ID gaps"); v = WARN
        out.append(dict(day=d, split=C.split_of(d), verdict={"OK": "PASS"}.get(v, v), reason="; ".join(reasons), valid_frac=m.get("valid_frac"), n_gaps=m.get("n_gaps"),
                        invalid_sec=m.get("invalid_sec"), trade_in_book=tib, snap_mismatch=m.get("snap_mismatch_median"), snaps_bad=sb, snaps_checked=sc,
                        crossed=crossed, n_rows=m.get("n_rows"), n_trades=m.get("n_trades"), seconds=m.get("seconds")))
    return pl.DataFrame(out, infer_schema_length=None) if out else pl.DataFrame({"day": []})


def write_quarantine(inst: str, dq: pl.DataFrame) -> list:
    bad = dq.filter(pl.col("verdict") == "FAIL")["day"].to_list() if dq.height and "verdict" in dq.columns else []
    p = U.quarantine_path(inst); p.parent.mkdir(parents=True, exist_ok=True)
    reasons = dict(zip(dq.filter(pl.col("verdict") == "FAIL")["day"].to_list(), dq.filter(pl.col("verdict") == "FAIL")["reason"].to_list())) if bad else {}
    p.write_text(json.dumps(dict(days=bad, reasons=reasons, created=time.strftime("%Y-%m-%d %H:%M:%S")), indent=2))
    return bad


def summarize(rows: list[dict]) -> str:
    n = {OK: 0, WARN: 0, FAIL: 0}
    for r in rows:
        n[r["status"]] += 1
    return "FAIL" if n[FAIL] else "WARN" if n[WARN] else "OK"


def print_rows(rows: list[dict], title: str):
    mark = {OK: "[ OK ]", WARN: "[WARN]", FAIL: "[FAIL]"}
    print(f"\n=== {title} ===")
    for r in rows:
        print(f"{mark[r['status']]} {r['check']:<58} {r['value']}" + (f"   <- {r['note']}" if r["note"] else ""))
