import hashlib

import numpy as np
import pandas as pd

df = pd.read_pickle("bars.pkl")
ref = pd.read_pickle("ref.pkl")
days = np.sort(df.d.unique())
print("sessions", len(days), "last", str(days[-1])[:10])
# usable decision dates
D = pd.DatetimeIndex(days)
n = len(D)
for start in ("2026-11-01", "2026-07-01", "2026-02-01", "2025-08-01"):
    i0 = int((start <= D).argmax())
    for h in (21, 63):
        last = n - 1 - h - 1  # entry = i+1, exit = i+1+h <= n-1
        c = max(0, last - i0 + 1)
        wk = pd.Series(D[i0 : last + 1]).dt.to_period("W").nunique() if c else 0
        print(
            start,
            h,
            "decision days",
            c,
            "weeks",
            wk,
            "disjoint windows",
            (n - 1 - i0 - 1) // h if n - 1 - i0 - 1 >= 0 else 0,
            "last",
            str(D[last])[:10] if c else "-",
        )
cs = set(ref.t)
df = df[df.t.isin(cs)]
df["dv"] = df.c * df.v
big = df.groupby("t").dv.median().nlargest(1500).index.union(["SPY"])
C = df[df.t.isin(big)].pivot(index="d", columns="t", values="c")
V = df[df.t.isin(big)].pivot(index="d", columns="t", values="dv")
spy = pd.read_pickle("bars.pkl").query("t=='SPY'").set_index("d").c.reindex(C.index)
med = V.rolling(60, min_periods=60).median()
s50 = C.rolling(50).mean()
s200 = C.rolling(200).mean()
trend = (s50 < C) & (s200 < C) & (s200 >= s200.shift(21))
end = int((C.index >= "2026-11-01").argmax())
refd = dict(list(ref.groupby("d")))
refk = sorted(refd)
rng = np.random.default_rng(7)
cost = 0.0020


def pick(i, N):
    d = C.index[i]
    r = refd[max(k for k in refk if k <= d)]
    m = med.iloc[i].reindex(r.t.unique()).dropna()
    ok = s200.iloc[i - 21].reindex(m.index).notna() & (C.iloc[i].reindex(m.index) >= 5)
    m = m[ok]
    cik = r.drop_duplicates("t").set_index("t").cik
    m = m.sort_values(ascending=False)
    m = m[~cik.reindex(m.index).duplicated() | cik.reindex(m.index).isna()][:200]

    def key(t):
        return hashlib.sha256(f"{d:%Y-%m-%d}|{t}".encode()).hexdigest()

    return sorted(m.index, key=key)[:N]


def lrsd(x, L):  # long-run SD per observation, Newey-West
    x = np.asarray(x) - np.mean(x)
    v = x @ x / len(x)
    for k in range(1, L + 1):
        v += 2 * (1 - k / (L + 1)) * (x[k:] @ x[:-k]) / len(x)
    return np.sqrt(max(v, 1e-12))


for h in (21, 63):
    idx = list(range(225, end - h - 2, 5))
    P = {i: pick(i, 40) for i in idx}
    for N in (20, 40):
        A = []
        T = []
        Df = []
        S = []
        for i in idx:
            t = P[i][:N]
            e = (C.iloc[i + 1 + h][t] / C.iloc[i + 1][t] - 1) - (
                spy.iloc[i + 1 + h] / spy.iloc[i + 1] - 1
            )
            e = e.fillna(-0.0)
            S.append(e.std())
            e = e.values
            w = trend.iloc[i][t].values
            T.append((w * (e - cost)).mean())
            u = rng.random((200, N)) < w.mean()
            A.append((u * (e - cost)).mean(1))
            same = rng.random((200, N)) < 0.7
            mix = np.where(same, w, rng.random((200, N)) < w.mean())
            Df.append((mix * (e - cost)).mean(1) - T[-1])
        A = np.array(A)
        Df = np.array(Df)
        L = int(np.ceil(h / 5)) + 2
        out = {
            "trend-vs-SPY": lrsd(T, L),
            "random-vs-SPY": np.median([lrsd(A[:, j], L) for j in range(200)]),
            "random-vs-trend": np.median([lrsd(A[:, j] - np.array(T), L) for j in range(200)]),
            "70%follow-vs-trend": np.median([lrsd(Df[:, j], L) for j in range(200)]),
        }
        print(
            f"h={h} N={N} weeks={len(idx)} stock excess SD {np.mean(S):.3f}  trend-long share {np.mean([trend.iloc[i][P[i][:N]].mean() for i in idx]):.2f}"
        )
        for k, s in out.items():
            print(
                "   ",
                k,
                f"long-run SD/week {s * 100:.2f}%",
                "weeks for 80% power, 1-sided 1.25%/2.5%:",
                {
                    d: (
                        round(((2.2414 + 0.8416) * s / d) ** 2),
                        round(((1.96 + 0.8416) * s / d) ** 2),
                    )
                    for d in (0.0025, 0.005, 0.01)
                },
            )
