"""Tier B panels: USD country-ETF panel (primary) and local headline-index panel (supporting).

Decision time: US close (NYSE). All country ETFs trade on the NYSE calendar, so the ETF panel
needs no cross-calendar alignment and never invents prices. Local indices keep their own local
calendars; their USD returns use FRED H.10 noon-ET rates (asynchronous by design; documented).
Raw files are only read.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from reguard.data.download.common import safe_name
from reguard.data.features import asset_features, forward_targets
from reguard.data.store import latest_snapshot, load_yaml

# Static market metadata (not point-in-time; used for grouping/C6 analysis, never as a model input
# that could leak future classification changes). MSCI class as of 2024.
META = {
    "US": ("North America", "DM", "USD"), "CA": ("North America", "DM", "CAD"),
    "JP": ("Asia-Pacific", "DM", "JPY"), "AU": ("Asia-Pacific", "DM", "AUD"), "NZ": ("Asia-Pacific", "DM", "NZD"),
    "HK": ("Asia-Pacific", "DM", "HKD"), "SG": ("Asia-Pacific", "DM", "SGD"),
    "GB": ("Europe", "DM", "GBP"), "DE": ("Europe", "DM", "EUR"), "FR": ("Europe", "DM", "EUR"),
    "IT": ("Europe", "DM", "EUR"), "ES": ("Europe", "DM", "EUR"), "NL": ("Europe", "DM", "EUR"),
    "SE": ("Europe", "DM", "SEK"), "CH": ("Europe", "DM", "CHF"), "DK": ("Europe", "DM", "DKK"),
    "NO": ("Europe", "DM", "NOK"), "FI": ("Europe", "DM", "EUR"), "AT": ("Europe", "DM", "EUR"),
    "BE": ("Europe", "DM", "EUR"), "IE": ("Europe", "DM", "EUR"), "IL": ("Middle East", "DM", "ILS"),
    "EU": ("Europe", "DM", "EUR"),
    "CN": ("Asia-Pacific", "EM", "CNY"), "IN": ("Asia-Pacific", "EM", "INR"), "KR": ("Asia-Pacific", "EM", "KRW"),
    "TW": ("Asia-Pacific", "EM", "TWD"), "MY": ("Asia-Pacific", "EM", "MYR"), "TH": ("Asia-Pacific", "EM", "THB"),
    "ID": ("Asia-Pacific", "EM", "IDR"), "PH": ("Asia-Pacific", "EM", "PHP"),
    "BR": ("Latin America", "EM", "BRL"), "MX": ("Latin America", "EM", "MXN"), "CL": ("Latin America", "EM", "CLP"),
    "PE": ("Latin America", "EM", "PEN"), "ZA": ("EMEA", "EM", "ZAR"), "TR": ("EMEA", "EM", "TRY"),
    "PL": ("EMEA", "EM", "PLN"), "SA": ("Middle East", "EM", "SAR"), "QA": ("Middle East", "EM", "QAR"),
    "AE": ("Middle East", "EM", "AED"),
    "AR": ("Latin America", "Standalone", "ARS"), "VN": ("Asia-Pacific", "Frontier", "VND"),
}


def _read_yahoo(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"].astype(str).str[:10])
    df = df.dropna(subset=["Adj Close" if "Adj Close" in df else "Close"])
    df = df[~df["Date"].duplicated(keep="last")].sort_values("Date").set_index("Date")
    return df


def load_fred(tb: dict) -> tuple[pd.DataFrame, dict]:
    """Wide FRED table (calendar of the FRED file) and {currency: USD-per-unit series}."""
    d = latest_snapshot("fred")
    series = {}
    for s in tb["fred_series"]["rates"] + tb["fred_series"]["fx"]:
        p = d / f"{s['id']}.csv"
        if not p.exists():
            continue
        x = pd.read_csv(p)
        x["Date"] = pd.to_datetime(x["Date"])
        series[s["id"]] = pd.to_numeric(x.set_index("Date").iloc[:, 0], errors="coerce")
    wide = pd.DataFrame(series).sort_index()
    usd_per = {}
    for s in tb["fred_series"]["fx"]:
        if s["id"] in wide:
            v = wide[s["id"]].where(wide[s["id"]] > 0)
            usd_per[s["currency"]] = v if s["quote"] == "usd_per" else 1.0 / v
    return wide, usd_per


def macro_features(cal: pd.DatetimeIndex, fred: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    lag = cfg["macro"]["rate_lag_days"]
    lim = cfg["macro"]["fx_max_ffill_days"]
    f = fred.reindex(cal.union(fred.index)).ffill(limit=lim).reindex(cal)
    out = pd.DataFrame(index=cal)
    out["m_rf_ann"] = f["DTB3"].shift(lag) / 100.0
    out["m_term"] = (f["DGS10"] - f["DTB3"]).shift(lag) / 100.0
    out["m_vix"] = f["VIXCLS"].shift(lag)
    out["m_vix_chg20"] = np.log(f["VIXCLS"]).diff(20).shift(lag)
    out["rf_daily"] = np.log1p(out["m_rf_ann"]) / 252.0
    return out


def fx_feature(cal: pd.DatetimeIndex, usd_per: pd.Series | None, cfg: dict) -> pd.Series:
    if usd_per is None:
        return pd.Series(np.nan, index=cal)
    lim = cfg["macro"]["fx_max_ffill_days"]
    v = usd_per.reindex(cal.union(usd_per.index)).ffill(limit=lim).reindex(cal)
    return np.log(v).diff(20).shift(cfg["macro"]["fx_lag_days"])


def build_etf_panel(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    tb = load_yaml("tier_b.yaml")
    ydir = latest_snapshot("yahoo") / "etfs"
    fred, usd_per = load_fred(tb)
    raw, checks = {}, []
    for e in tb["country_etfs"]:
        p = ydir / f"{safe_name(e['ticker'])}.csv"
        if not p.exists():
            checks.append({"ticker": e["ticker"], "status": "MISSING_FILE"})
            continue
        raw[e["ticker"]] = (e, _read_yahoo(p))
    cal = raw[cfg["tierb"]["world_proxy"]][1].index
    macro = macro_features(cal, fred, cfg)
    maxr = cfg["tierb"]["max_abs_daily_logret"]
    spy = np.log(raw[cfg["tierb"]["world_proxy"]][1]["Adj Close"]).diff()

    frames = []
    for t, (e, df) in raw.items():
        off_cal = (~df.index.isin(cal)).sum()
        df = df[df.index.isin(cal)]
        ret = np.log(df["Adj Close"]).diff()
        n_break = int((ret.abs() > maxr).sum())
        ret = ret.where(ret.abs() <= maxr)
        # total-return cross-check: (Close + Dividend) / previous Close vs Adj Close return
        tr = np.log((df["Close"] + df.get("Dividends", 0.0)) / df["Close"].shift())
        diff = (tr - ret).abs().dropna()
        tol = cfg["tierb"]["tr_crosscheck_tol"]
        checks.append({
            "ticker": t, "status": "OK", "first": df.index.min().date(), "last": df.index.max().date(),
            "rows": len(df), "off_calendar_rows": int(off_cal), "breaks_set_missing": n_break,
            "zero_volume_share": round(float((df["Volume"] == 0).mean()), 4),
            "tr_check_median_abs": float(diff.median()) if len(diff) else np.nan,
            "tr_check_share_above_tol": float((diff > tol).mean()) if len(diff) else np.nan,
            "dividend_days": int((df.get("Dividends", 0) > 0).sum()),
        })
        a = pd.DataFrame({"ret": ret, "dollar_vol": df["Close"] * df["Volume"]})
        feat = asset_features(a, cfg, bench_ret=spy if t != cfg["tierb"]["world_proxy"] else None)
        m = macro.reindex(a.index)
        tg = forward_targets(a["ret"].iloc[1:], cfg["horizons"], rf_daily=m["rf_daily"].iloc[1:])
        region, cls, ccy = META.get(e["country"], ("?", "?", "?"))
        out = pd.concat([a[["ret"]], feat, m.drop(columns=["rf_daily"]), tg], axis=1)
        out["m_fx_chg20"] = fx_feature(a.index, usd_per.get(ccy) if ccy != "USD" else None, cfg).reindex(a.index)
        if ccy == "USD":
            out["m_fx_chg20"] = 0.0
        out.insert(0, "asset", t)
        out.insert(0, "market", e["country"])
        out["region"], out["msci_class"], out["currency"] = region, cls, ccy
        out["rf_daily"] = m["rf_daily"]
        frames.append(out.iloc[1:].reset_index(names="date"))
    panel = pd.concat(frames, ignore_index=True).sort_values(["date", "asset"]).reset_index(drop=True)
    return panel, pd.DataFrame(checks)


def build_index_panel(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    tb = load_yaml("tier_b.yaml")
    ydir = latest_snapshot("yahoo") / "indices"
    _, usd_per = load_fred(tb)
    maxr = cfg["tierb"]["max_abs_daily_logret"]
    lim = cfg["macro"]["fx_max_ffill_days"]
    frames, checks = [], []
    for e in tb["local_indices"]:
        if e["ticker"] == "^VIX":
            continue
        p = ydir / f"{safe_name(e['ticker'])}.csv"
        if not p.exists():
            checks.append({"ticker": e["ticker"], "status": "MISSING_FILE"})
            continue
        df = _read_yahoo(p)
        px = df["Close"].where(df["Close"] > 0)
        ret = np.log(px).diff()
        n_break = int((ret.abs() > maxr).sum())
        ret = ret.where(ret.abs() <= maxr)
        ccy = e["currency"]
        if ccy == "USD":
            fx_ret = pd.Series(0.0, index=df.index)
        elif ccy in usd_per:
            v = usd_per[ccy]
            fx = v.reindex(df.index.union(v.index)).ffill(limit=lim).reindex(df.index)
            fx_ret = np.log(fx).diff()
        else:
            fx_ret = pd.Series(np.nan, index=df.index)
        a = pd.DataFrame({"ret": ret})
        feat = asset_features(a, cfg)
        tg = forward_targets(ret.iloc[1:], cfg["horizons"])
        tgu = forward_targets((ret + fx_ret).iloc[1:], cfg["horizons"])
        tgu = tgu[[c for c in tgu.columns if c.startswith("y_ret")]].add_prefix("usd_")
        out = pd.concat([a, feat, tg, tgu], axis=1)
        out["ret_usd"] = ret + fx_ret
        out.insert(0, "asset", e["ticker"])
        out.insert(0, "market", e["country"])
        out["currency"] = ccy
        frames.append(out.iloc[1:].reset_index(names="date"))
        checks.append({"ticker": e["ticker"], "status": "OK", "first": df.index.min().date(),
                       "last": df.index.max().date(), "rows": len(df), "breaks_set_missing": n_break,
                       "usd_available": bool(ccy == "USD" or ccy in usd_per),
                       "zero_volume_share": round(float((df["Volume"] == 0).mean()), 4)})
    panel = pd.concat(frames, ignore_index=True).sort_values(["date", "asset"]).reset_index(drop=True)
    return panel, pd.DataFrame(checks)
