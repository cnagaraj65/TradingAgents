import sys

import numpy as np

seed = int(sys.argv[1])
rng = np.random.default_rng(seed)


def idx(n, b, B):
    p = 1 / b
    picks = np.empty((B, n), int)
    picks[:, 0] = rng.integers(0, n, B)
    r = rng.random((B, n))
    s = rng.integers(0, n, (B, n))
    for t in range(1, n):
        picks[:, t] = np.where(r[:, t] < p, s[:, t], (picks[:, t - 1] + 1) % n)
    return picks


R = 6000
k = 5
b = 8
for n in [int(a) for a in sys.argv[2:]] or (26, 52, 78, 104):  # calib.py SEED [DATES ...]
    M = []
    S = []
    for _ in range(12):
        picks = idx(n, b, 1000)
        e = rng.standard_t(5, (R // 12, n + k - 1)) / np.sqrt(5 / 3)
        X = np.stack([np.convolve(x, np.ones(k) / k, "valid") for x in e])
        M += list(X.mean(1))
        S += [x[picks].mean(1).std() for x in X]
    M = np.array(M)
    S = np.array(S)
    t = M / S
    c975 = np.quantile(np.abs(t), 0.95)
    d = np.linspace(0, 2, 401)
    pw = np.array([((M + x) / S > c975).mean() for x in d])
    mde = d[(pw >= 0.8).argmax()]
    u = {
        "SPY-trendlike 2.20%": 2.20,
        "SPY-random 1.71%": 1.71,
        "trend-random 2.03%": 2.03,
        "trend-70%follow 0.97%": 0.97,
    }
    print(
        f"n={n} multiplier {c975:.2f} | smallest effect found 80% of the time: {mde:.3f} SD ->",
        {a: round(mde * v, 2) for a, v in u.items()},
    )
