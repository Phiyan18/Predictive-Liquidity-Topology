"""
Stores everything about a run so it can be cited, compared and reproduced:
  reports/runs/<timestamp>_<tag>/
      config.json     protocol, instruments, python/package versions, git commit (if any)
      <stage>.log     full console output of each stage
      stages.json     status + seconds per stage
      *.csv           ablation / drop-group / mechanism / sim tables produced by the run
      summary.md      human-readable one-pager
(per-day panels / features / tda / targets live in work/<inst>/<stage>/ and are never recomputed if they exist)
"""
from __future__ import annotations
import contextlib, io, json, platform, subprocess, sys, time
from pathlib import Path
import config as C


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def _git():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=C.ROOT).stdout.strip() or None
    except Exception:
        return None


class RunStore:
    def __init__(self, tag: str, resume: str | None = None):
        self.dir = Path(C.REPORTS) / "runs" / (resume if resume else f"{time.strftime('%Y%m%d_%H%M%S')}_{tag}")
        self.resumed = bool(resume) and self.dir.exists()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.stages: list[dict] = []
        if self.resumed and (self.dir / "stages.json").exists():
            try:
                self.stages = json.loads((self.dir / "stages.json").read_text())
            except Exception:
                self.stages = []
        self.notes: list[str] = []
        import numpy, polars, lightgbm, gudhi
        meta = dict(tag=tag, started=time.strftime("%Y-%m-%d %H:%M:%S"), proto=str(C.PROTO), instruments={k: str(v) for k, v in C.INSTRUMENTS.items()},
                    window=dict(last_day=C.LAST_DAY, n_days=C.N_DAYS, split_fractions=C.SPLIT_FRACTIONS), git=_git(),
                    python=sys.version.split()[0], platform=platform.platform(),
                    packages=dict(numpy=numpy.__version__, polars=polars.__version__, lightgbm=lightgbm.__version__, gudhi=gudhi.__version__))
        if not self.resumed:
            (self.dir / "config.json").write_text(json.dumps(meta, indent=2))

    def is_done(self, name: str) -> bool:
        return (self.dir / f".done_{name}").exists()

    @contextlib.contextmanager
    def stage(self, name: str):
        """Usage: with rs.stage('4_tda') as st: ...   -> st['ok'] is False if the stage raised."""
        st = {"stage": name, "ok": True, "seconds": None, "error": None}
        log = open(self.dir / f"{name}.log", "a" if self.resumed else "w", encoding="utf-8")
        orig, t0 = sys.stdout, time.time()
        sys.stdout = _Tee(orig, log)
        print(f"\n########## {name}  ({time.strftime('%H:%M:%S')})")
        try:
            yield st
        except (Exception, SystemExit) as e:
            st["ok"], st["error"] = False, f"{type(e).__name__}: {e}"
            print("STAGE FAILED:", st["error"])
        finally:
            st["seconds"] = round(time.time() - t0, 1)
            if st["ok"]:
                (self.dir / f".done_{name}").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
            sys.stdout = orig
            log.close()
            self.stages.append(st)
            (self.dir / "stages.json").write_text(json.dumps(self.stages, indent=2))

    def note(self, text: str):
        self.notes.append(text)

    def write_summary(self, title: str, extra: str = ""):
        lines = [f"# {title}", "", f"Run folder: `{self.dir}`", "", "## Stages", "", "| stage | status | seconds |", "|---|---|---|"]
        for s in self.stages:
            lines.append(f"| {s['stage']} | {'ok' if s['ok'] else 'FAILED: ' + str(s['error'])} | {s['seconds']} |")
        if self.notes:
            lines += ["", "## Notes", ""] + [f"- {n}" for n in self.notes]
        if extra:
            lines += ["", extra]
        lines += ["", "## Files", ""] + [f"- {p.name}" for p in sorted(self.dir.iterdir())]
        (self.dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
        print(f"\nresults stored in: {self.dir}\n(summary.md, config.json, stages.json, per-stage .log, and result CSVs)")
