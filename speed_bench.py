"""
Phase 11 - speed benchmarks.  Measure before optimising:
    python speed_bench.py            # synthetic windows, no data needed
Reports ms/window for single-venue (2D) and cross-venue (3D) persistence, and replay throughput if a raw day exists.
Decision rule: if PH ms/window >> signal half-life (printed by `sim`), it is a research result, not tradable, in Python.
Next steps if you need more speed: larger stride, drop the superlevel family, coarser bins, vineyards/zigzag, C++/Rust port of
the cubical complex (the algorithm is a union-find over a grid - small and portable).
"""
import time
import numpy as np
import config as C
import tda_features as T
import tda_cross as X


def bench(fn, n=200):
    fn(); t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n * 1000


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    K = C.PROTO.n_bins
    for W, bins in ((50, 2 * K), (50, 2 * 10), (25, 2 * K), (50, 2 * 40)):
        Z = np.log1p(rng.lognormal(0, .6, (W, bins)))
        print(f"2D window {W}x{bins}: {bench(lambda: T.window_features(Z, C.PROTO, None, bins // 2)):6.2f} ms (3 filtrations, no distances)")
    Z3 = np.log1p(rng.lognormal(0, .6, (3, X.WC, 2 * K)))
    print(f"3D cross-venue 3x{X.WC}x{2*K}: {bench(lambda: X.cross_features(Z3, C.PROTO)):6.2f} ms")
    prev = T.window_features(np.log1p(rng.lognormal(0, .6, (50, 2 * K))), C.PROTO, None, K)[1]
    Z = np.log1p(rng.lognormal(0, .6, (50, 2 * K)))
    print(f"2D window incl. bottleneck vs previous: {bench(lambda: T.window_features(Z, C.PROTO, prev, K)):6.2f} ms")
    per_day = 86_400_000 / C.PROTO.grid_ms / C.PROTO.stride
    print(f"\nsamples/day at stride {C.PROTO.stride}: {per_day:,.0f}  -> single core ~ "
          f"{per_day * bench(lambda: T.window_features(Z, C.PROTO, prev, K), 50) / 1000 / 60:.0f} min/day for TDA")
