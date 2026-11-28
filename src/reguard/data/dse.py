"""Bangladesh DSE panel (frontier test market) from the Mendeley datasets. Raw files are only read.

Main source (A, 23553sm4tn_v4): returns from UNADJUSTED closes; on corporate-action days (the
Adjusted/UnAdjusted factor jumps) the adjusted return is used if it is plausible. The vendor's
adjusted series alone is not trusted: for some tickers its factor flips day to day.
Audit source (B, 5mww8rb9td_v1): used only to measure survivorship (stopped/delisted equities
missing from A). Its candidate series violate DSE price limits too often to be merged.
Prices are in BDT; DSE targets are given raw and market-relative (vs DSEX), so no FX is needed.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from reguard.data.features import asset_features, forward_targets
from reguard.data.store import RAW_ROOT


def _dse_root(cfg: dict, key: str):
    return RAW_ROOT / "dse_mendeley" / cfg["dse"][key]


def is_non_equity(ticker: str, patterns: list[str], tickers: list[str] | None = None) -> bool:
    return ticker in set(tickers or []) or any(re.search(p, ticker) for p in patterns)


def regime_flag(dates: pd.Index, cfg: dict) -> pd.Series:
    flag = pd.Series(0, index=dates, dtype="int8")
    for a, b in cfg["dse"].get("regimes", {}).values():
        flag[(dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b))] = 1
    return flag


def load_main(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merged A data (equities + market index) with hybrid returns and quality flags."""
    d = cfg["dse"]
    root = _dse_root(cfg, "main_source")
    meta = pd.read_csv(root / "metadata" / "company_metadata.csv")
    adj = pd.read_csv(root / "Full Raw Data" / "Adjusted.csv")
    una = pd.read_csv(root / "Full Raw Data" / "UnAdjusted.csv")
    for x in (adj, una):
        x["Date"] = pd.to_datetime(x["Date"])
        x["Ticker"] = x["Ticker"].astype(str).str.strip().str.upper()
    m = una.merge(adj[["Date", "Ticker", "Close"]], on=["Date", "Ticker"], how="left", suffixes=("_u", "_a"))
    m = m[m["Date"] >= pd.Timestamp(d["start"])]
    m = m.drop_duplicates(["Ticker", "Date"]).sort_values(["Ticker", "Date"])
    eq = set(meta.loc[meta["Instrument_Type"] == "Equity", "Ticker"].str.strip().str.upper())
    eq = {t for t in eq if not is_non_equity(t, d["non_equity_patterns"], d.get("non_equity_tickers"))}
    keep = m["Ticker"].isin(eq | {d["market_index"]})
    m = m[keep & (m["Close_u"] > 0)].copy()

    g = m.groupby("Ticker", sort=False)
    ru = g["Close_u"].pct_change(fill_method=None)
    ra = g["Close_a"].pct_change(fill_method=None)
    fac = np.log(m["Close_a"] / m["Close_u"])
    dfac = fac - fac.groupby(m["Ticker"]).shift()
    ca = dfac.abs() > d["ca_factor_jump"]
    use_adj = ca & (ra.abs() <= d["ca_max_abs_ret"])
    r = ru.where(~use_adj, ra)
    brk = r.abs() > d["break_abs_ret"]
    m["simple_ret"] = r.where(~brk)
    m["ret"] = np.log1p(m["simple_ret"])
    m["flag_ca_adjusted"] = use_adj
    m["flag_ca_implausible"] = ca & ~use_adj
    m["flag_break"] = brk
    m["traded_value"] = m["Close_u"] * m["Volume"]
    quality = pd.DataFrame({
        "metric": ["rows", "tickers_equity", "ca_days_adjusted", "ca_days_adjusted_implausible_kept_unadjusted",
                   "breaks_set_missing", "zero_volume_rows"],
        "value": [len(m), m.loc[m["Ticker"] != d["market_index"], "Ticker"].nunique(), int(use_adj.sum()),
                  int((ca & ~use_adj).sum()), int(brk.sum()), int((m["Volume"] == 0).sum())],
    })
    return m, quality


def market_calendar(m: pd.DataFrame, cfg: dict) -> pd.DatetimeIndex:
    """DSE trading days: days on which the market index or >= 20 equities have a record."""
    idx_days = set(m.loc[m["Ticker"] == cfg["dse"]["market_index"], "Date"])
    cnt = m.groupby("Date")["Ticker"].nunique()
    return pd.DatetimeIndex(sorted(idx_days | set(cnt[cnt >= 20].index)))


def compute_universe(tv: pd.DataFrame, cal: pd.DatetimeIndex, cfg: dict) -> pd.DataFrame:
    """Point-in-time liquidity universe.

    tv: wide traded value (rows = market days `cal`, cols = tickers); NaN where the stock has no
    record (not traded / not listed). At each month's last trading day d, uses rows <= d only.
    Returns long table: decision_date, effective_from, effective_to, ticker, rank, med_value.
    """
    u = cfg["dse"]["universe"]
    tv = tv.reindex(cal)
    traded = tv.notna() & (tv > 0)
    listed = tv.notna().cumsum() > 0                     # appeared at least once so far
    val0 = tv.fillna(0.0).where(listed)                  # non-traded listed days count as zero value
    med = val0.rolling(u["liq_lookback"], min_periods=u["liq_lookback"]).median()
    pres = traded.rolling(u["presence_lookback"], min_periods=u["presence_lookback"]).mean()
    pos = pd.Series(np.arange(len(cal)), index=cal)
    last_trade_pos = pd.DataFrame(np.where(traded, pos.to_numpy()[:, None], np.nan), index=cal,
                                  columns=tv.columns).ffill()
    stale = pos.to_numpy()[:, None] - last_trade_pos
    month_end = pd.Series(cal, index=cal).groupby(cal.to_period("M")).max().to_numpy()
    rows = []
    for i, d in enumerate(month_end):
        ok = (pres.loc[d] >= u["min_presence"]) & (stale.loc[d] <= u["max_stale_days"]) & med.loc[d].gt(0)
        cand = med.loc[d][ok].sort_values(ascending=False).head(u["top_n"])
        nxt = cal[cal > d]
        if len(nxt) == 0:
            break
        eff_from = nxt[0]
        eff_to = month_end[i + 1] if i + 1 < len(month_end) else cal[-1]
        for rank, (t, v) in enumerate(cand.items(), 1):
            rows.append((d, eff_from, eff_to, t, rank, float(v)))
    return pd.DataFrame(rows, columns=["decision_date", "effective_from", "effective_to", "ticker", "rank", "med_value"])


def build_dse_panel(cfg: dict) -> dict:
    d = cfg["dse"]
    m, quality = load_main(cfg)
    cal = market_calendar(m, cfg)
    data_end = cal[-1]
    cal_pos = pd.Series(np.arange(len(cal)), index=cal)
    mkt = m[m["Ticker"] == d["market_index"]].set_index("Date")["ret"].reindex(cal)

    eq = m[m["Ticker"] != d["market_index"]]
    tv = eq.pivot_table(index="Date", columns="Ticker", values="traded_value", aggfunc="last").reindex(cal)
    universe = compute_universe(tv, cal, cfg)

    frames, life = [], []
    stale = d["delisting"]["stale_days"]
    for t, g in eq.groupby("Ticker", sort=True):
        g = g.set_index("Date").sort_index()
        g = g[g.index.isin(cal)]
        if len(g) < 30:
            continue
        last = g.index[-1]
        stopped = (cal_pos[data_end] - cal_pos[last]) > stale
        a = pd.DataFrame({"ret": g["ret"], "dollar_vol": g["traded_value"]})
        feat = asset_features(a, cfg, bench_ret=mkt)
        dl = d["delisting"].get("overrides", {}).get(t, d["delisting"]["return_main"])
        tg = forward_targets(a["ret"].iloc[1:], cfg["horizons"], bench_ret=mkt.reindex(a.index).iloc[1:],
                             end_value=dl if stopped else None)
        out = pd.concat([a[["ret"]], feat, tg], axis=1)
        out["close_unadj"] = g["Close_u"]
        out["traded_value"] = g["traded_value"]
        out["flag_ca_adjusted"] = g["flag_ca_adjusted"]
        out["flag_break"] = g["flag_break"]
        out["days_since_prev_trade"] = cal_pos.reindex(g.index).diff().to_numpy()
        out["stopped_trading"] = stopped
        out["delisting_return"] = dl if stopped else np.nan
        out["regime_floor_price"] = regime_flag(out.index, cfg).to_numpy()
        out.insert(0, "asset", t)
        out.insert(0, "market", "BD")
        frames.append(out.iloc[1:].reset_index(names="date"))
        life.append({"ticker": t, "first": g.index[0].date(), "last": last.date(), "rows": len(g),
                     "stopped_trading": bool(stopped), "delisting_return_used": dl if stopped else None})
    panel = pd.concat(frames, ignore_index=True)

    # membership flag: (date, ticker) is in the universe if date in [effective_from, effective_to]
    parts = []
    for (f, to), u in universe.groupby(["effective_from", "effective_to"]):
        days = cal[(cal >= f) & (cal <= to)]
        parts.append(pd.DataFrame({"date": np.repeat(days, len(u)),
                                   "asset": np.tile(u["ticker"].to_numpy(), len(days)),
                                   "univ_rank": np.tile(u["rank"].to_numpy(), len(days))}))
    mem = pd.concat(parts, ignore_index=True)
    panel = panel.merge(mem, on=["date", "asset"], how="left")
    panel["in_universe"] = panel["univ_rank"].notna()
    panel = panel.sort_values(["date", "asset"]).reset_index(drop=True)

    market = pd.DataFrame({"date": cal, "mkt_ret": mkt.to_numpy()})
    return {"panel": panel, "universe": universe, "lifetimes": pd.DataFrame(life),
            "quality": quality, "market": market, "calendar": cal}


def survivorship_audit(cfg: dict) -> pd.DataFrame:
    """Compare source B against A: which equities stopped trading after the panel start but are
    missing from A, and could they be recovered? Renames are detected by matching closes."""
    d = cfg["dse"]
    A = pd.read_csv(_dse_root(cfg, "main_source") / "Full Raw Data" / "UnAdjusted.csv")
    A["Date"] = pd.to_datetime(A["Date"])
    A["Ticker"] = A["Ticker"].astype(str).str.strip().str.upper()
    B = pd.read_csv(_dse_root(cfg, "audit_source") / "DSE_Data.csv")
    B["Date"] = pd.to_datetime(B["Date"])
    B["Ticker"] = B["Trading_Code"].astype(str).str.strip().str.upper()
    B = B[B["Date"] >= pd.Timestamp(d["start"])]
    a_tickers = set(A["Ticker"])
    wide = A.pivot_table(index="Date", columns="Ticker", values="Close", aggfunc="last")
    b_end = B["Date"].max()
    rows = []
    for t, g in B[~B["Ticker"].isin(a_tickers)].groupby("Ticker"):
        g = g.sort_values("Date")
        dup = g["Date"].duplicated(keep=False).sum()
        s = g.drop_duplicates("Date", keep=False).set_index("Date")["Close"]
        s = s[s > 0]
        r = s.pct_change()
        shared = s[s.index.isin(wide.index)]
        best, share = "", 0.0
        if len(shared) >= 20:
            W = wide.loc[shared.index]
            match = ((W.div(shared, axis=0) - 1).abs() < d["rename_price_tol"]).mean()
            best, share = str(match.idxmax()), float(match.max())
        if is_non_equity(t, d["non_equity_patterns"], d.get("non_equity_tickers")):
            cls = "non_equity"
        elif share >= d["rename_match_share"]:
            cls = f"rename_of_{best}"
        elif not (len(s) and s.index.max() < b_end - pd.Timedelta(days=30)):
            cls = "active_at_B_end_not_in_A"
        elif len(s) < 120:
            cls = "too_short"
        elif (r.abs() > 0.11).mean() > 0.01:
            cls = "unusable_price_limit_violations"
        else:
            cls = "recoverable"
        rows.append({"ticker_B": t, "rows_post_start": len(g), "duplicate_rows": int(dup),
                     "first": s.index.min().date() if len(s) else None,
                     "last": s.index.max().date() if len(s) else None,
                     "ends_before_B_end": bool(len(s) and s.index.max() < b_end - pd.Timedelta(days=30)),
                     "best_A_match": best, "match_share": round(share, 3),
                     "share_abs_ret_gt_11pct": round(float((r.abs() > 0.11).mean()), 4) if len(r) > 1 else np.nan,
                     "classification": cls})
    return pd.DataFrame(rows).sort_values(["classification", "ticker_B"])
