import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from dotenv import dotenv_values

out = pathlib.Path(sys.argv[1])
k = dotenv_values(r"C:/StockAI/stockai/.env")["POLYGON_API_KEY"]
s = requests.Session()


def g(url, **p):
    for a in range(6):
        try:
            r = s.get(
                url if url.startswith("http") else "https://api.polygon.io" + url,
                params={**p, "apiKey": k},
                timeout=60,
            )
            if r.status_code == 200:
                return r.json()
            if r.status_code != 429:
                raise SystemExit(f"HTTP {r.status_code}")
        except requests.RequestException:
            pass
        time.sleep(2 * (a + 1))
    raise SystemExit("gave up")


days = pd.bdate_range("2022-01-03", "2026-12-24")


def day(d):
    j = g(f"/v2/aggs/grouped/locale/us/market/stocks/{d:%Y-%m-%d}", adjusted="true")
    return [(d, r["T"], r["c"], r["v"]) for r in j.get("results", []) or []]


with ThreadPoolExecutor(8) as ex:
    rows = [x for part in ex.map(day, days) for x in part]
df = pd.DataFrame(rows, columns=["d", "t", "c", "v"])
print(len(df), df.d.nunique())
df.to_pickle(out / "bars.pkl")


def ref(d):
    j = g(
        "/v3/reference/tickers",
        market="stocks",
        type="CS",
        active="true",
        date=f"{d:%Y-%m-%d}",
        limit=1000,
    )
    r = j["results"]
    while j.get("next_url"):
        j = g(j["next_url"])
        r += j.get("results", [])
    return [(d, x["ticker"], x.get("cik")) for x in r]


with ThreadPoolExecutor(4) as ex:
    rr = [x for part in ex.map(ref, pd.date_range("2022-10-01", "2026-12-01", freq="MS")) for x in part]
r = pd.DataFrame(rr, columns=["d", "t", "cik"])
r.to_pickle(out / "ref.pkl")
print(len(r), r.groupby("d").size().describe())
