from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

RETRACEMENT_RATIOS: tuple[float, ...] = (0.236, 0.382, 0.500, 0.618, 0.786)
EXTENSION_RATIOS: tuple[float, ...] = (1.000, 1.272, 1.618, 2.000, 2.618)
KEY_CONFLUENCE_RATIOS: set[float] = {0.382, 0.500, 0.618, 1.618}

INDEX_SPECS: list[tuple[str, str]] = [
    ("加權股價指數", "^TWII"),
    ("NASDAQ", "^IXIC"),
    ("S&P 500", "^GSPC"),
    ("費城半導體", "^SOX"),
]

MACRO_SPECS: list[tuple[str, str, str]] = [
    ("10Y 美債殖利率", "^TNX", "%"),
    ("美元指數", "DX-Y.NYB", ""),
    ("VIX 恐慌指數", "^VIX", ""),
    ("USD/TWD 匯率", "TWD=X", ""),
]


@dataclass
class FibLevel:
    timeframe: str      # "3M" | "1Y"
    kind: str           # "retracement" | "extension"
    ratio: float
    price: float


@dataclass
class ConfluenceZone:
    low: float
    high: float
    kind: str           # "retracement" | "extension" | "mixed"
    spread_pct: float
    tier: str           # "T1" | "T2" | "T3" | "T4" | "FB"
    score: float
    label: str
    is_confluence: bool = True

    @property
    def mid(self) -> float:
        return (self.low + self.high) / 2.0


@dataclass
class SandwichSlot:
    zone: ConfluenceZone
    dist_pct: float
    mode: str           # "confluence_retracement" | "confluence_extension" | "fallback" | "fallback_far"


@dataclass
class IndexReportInput:
    name: str
    symbol: str
    spot: float
    as_of_date: str
    closes: list[float]
    high_3m: float
    low_3m: float
    high_1y: float
    low_1y: float
    atr_pct: Optional[float] = None


def calc_sma(values: list[float], period: int) -> Optional[float]:
    if len(values) < period or period <= 0:
        return None
    return float(sum(values[-period:]) / period)


def calc_rsi(values: list[float], period: int = 14) -> Optional[float]:
    if len(values) <= period:
        return None
    gains: list[float] = []
    losses: list[float] = []
    for i in range(-period, 0):
        diff = values[i] - values[i - 1]
        gains.append(max(diff, 0.0))
        losses.append(max(-diff, 0.0))
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return float(100.0 - (100.0 / (1.0 + rs)))


def build_fib_levels(timeframe: str, swing_high: float, swing_low: float) -> list[FibLevel]:
    span = swing_high - swing_low
    if span <= 0:
        return []
    levels: list[FibLevel] = []
    for r in RETRACEMENT_RATIOS:
        levels.append(FibLevel(timeframe=timeframe, kind="retracement", ratio=r, price=swing_high - span * r))
    for r in EXTENSION_RATIOS:
        levels.append(FibLevel(timeframe=timeframe, kind="extension", ratio=r, price=swing_low + span * r))
    return levels


def calc_spread_pct(p_3m: float, p_1y: float, mode: str = "mid") -> float:
    if p_3m <= 0 or p_1y <= 0:
        return float("inf")
    if mode == "min":
        denom = min(p_3m, p_1y)
    elif mode == "3m":
        denom = p_3m
    else:
        denom = (p_3m + p_1y) / 2.0
    return abs(p_3m - p_1y) / denom * 100.0


def score_confluence(
    lvl_3m: FibLevel,
    lvl_1y: FibLevel,
    spot: float,
    max_spread_pct: float = 2.0,
    spread_mode: str = "mid",
) -> Optional[ConfluenceZone]:
    spread = calc_spread_pct(lvl_3m.price, lvl_1y.price, mode=spread_mode)
    if spread > max_spread_pct:
        return None

    if spread <= 0.5:
        tier = "T1"
        base_score = 100.0 - (spread / 0.5) * 10.0
    elif spread <= 1.0:
        tier = "T2"
        base_score = 89.0 - ((spread - 0.5) / 0.5) * 14.0
    elif spread <= 1.5:
        tier = "T3"
        base_score = 74.0 - ((spread - 1.0) / 0.5) * 19.0
    else:
        tier = "T4"
        base_score = 54.0 - ((spread - 1.5) / 0.5) * 19.0

    same_kind = lvl_3m.kind == lvl_1y.kind
    bonus = 0.0
    if same_kind:
        bonus += 5.0
    if lvl_3m.ratio in KEY_CONFLUENCE_RATIOS and lvl_1y.ratio in KEY_CONFLUENCE_RATIOS:
        bonus += 4.0

    mid = (lvl_3m.price + lvl_1y.price) / 2.0
    dist_pct = abs(mid - spot) / spot * 100.0 if spot > 0 else 999.0
    if dist_pct <= 5.0:
        bonus += 4.0
    elif dist_pct <= 15.0:
        bonus += 2.0

    tier_cap = {"T1": 100.0, "T2": 92.0, "T3": 76.0, "T4": 58.0}[tier]
    final_score = min(tier_cap, round(base_score + bonus, 2))

    kind = lvl_3m.kind if same_kind else "mixed"
    kind_3m_zh = "回撤" if lvl_3m.kind == "retracement" else "擴張"
    kind_1y_zh = "回撤" if lvl_1y.kind == "retracement" else "擴張"
    label = f"3M {kind_3m_zh} {lvl_3m.ratio*100:.1f}% × 1Y {kind_1y_zh} {lvl_1y.ratio*100:.1f}%"

    return ConfluenceZone(
        low=min(lvl_3m.price, lvl_1y.price),
        high=max(lvl_3m.price, lvl_1y.price),
        kind=kind,
        spread_pct=round(spread, 2),
        tier=tier,
        score=final_score,
        label=label,
        is_confluence=True,
    )


def build_confluence_zones(
    levels_3m: list[FibLevel],
    levels_1y: list[FibLevel],
    spot: float,
    max_spread_pct: float = 2.0,
    spread_mode: str = "mid",
) -> list[ConfluenceZone]:
    zones: list[ConfluenceZone] = []
    for l3 in levels_3m:
        for l1 in levels_1y:
            z = score_confluence(l3, l1, spot=spot, max_spread_pct=max_spread_pct, spread_mode=spread_mode)
            if z is not None:
                zones.append(z)
    zones.sort(key=lambda z: (-z.score, z.spread_pct, abs(z.mid - spot)))
    return zones


def effective_max_dist(atr_pct: Optional[float], vix: Optional[float]) -> float:
    base = 0.20
    if atr_pct is not None:
        base = max(0.15, min(0.35, atr_pct * 4.0))
    if vix is not None and vix >= 25.0:
        base = max(base, 0.28)
    return base


def select_sandwich_zones(
    spot: float,
    zones: list[ConfluenceZone],
    fallback_levels: list[tuple[str, float]],
    max_dist_pct: float = 0.20,
    prefer_retracement: bool = True,
) -> dict[str, Optional[SandwichSlot]]:
    def dist_pct(val: float) -> float:
        return abs(val - spot) / spot if spot > 0 else 999.0

    def pick(direction: str) -> Optional[SandwichSlot]:
        candidates: list[tuple[float, ConfluenceZone]] = []
        for z in zones:
            if direction == "below" and z.mid <= spot:
                candidates.append((dist_pct(z.high), z))
            elif direction == "above" and z.mid >= spot:
                candidates.append((dist_pct(z.low), z))

        if prefer_retracement:
            ret_core = [
                (d, z)
                for d, z in candidates
                if z.kind == "retracement" and z.tier in {"T1", "T2"} and d <= max_dist_pct
            ]
            if ret_core:
                d, z = min(ret_core, key=lambda x: (x[0], -x[1].score))
                return SandwichSlot(zone=z, dist_pct=d, mode="confluence_retracement")

            ret_any = [
                (d, z)
                for d, z in candidates
                if z.kind == "retracement" and d <= max_dist_pct
            ]
            if ret_any:
                d, z = min(ret_any, key=lambda x: (x[0], -x[1].score))
                return SandwichSlot(zone=z, dist_pct=d, mode="confluence_retracement")

        near_any = [(d, z) for d, z in candidates if d <= max_dist_pct]
        if near_any:
            d, z = min(near_any, key=lambda x: (x[0], -x[1].score))
            mode = "confluence_extension" if z.kind == "extension" else "confluence_retracement"
            return SandwichSlot(zone=z, dist_pct=d, mode=mode)

        fb_candidates = [
            (name, lvl, dist_pct(lvl))
            for name, lvl in fallback_levels
            if (direction == "below" and lvl <= spot) or (direction == "above" and lvl >= spot)
        ]
        if fb_candidates:
            near_fb = [x for x in fb_candidates if x[2] <= max_dist_pct]
            pool = near_fb if near_fb else fb_candidates
            name, lvl, d = min(pool, key=lambda x: x[2])
            fb_zone = ConfluenceZone(
                low=lvl,
                high=lvl,
                kind="mixed",
                spread_pct=0.0,
                tier="FB",
                score=0.0,
                label=name,
                is_confluence=False,
            )
            return SandwichSlot(zone=fb_zone, dist_pct=d, mode="fallback" if near_fb else "fallback_far")

        return None

    return {"floor": pick("below"), "ceiling": pick("above")}


def _normalize_yf_close(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["High", "Low", "Close"])
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        if symbol in df.columns.get_level_values(-1):
            df = df.xs(symbol, axis=1, level=-1)
        elif symbol in df.columns.get_level_values(0):
            df = df[symbol]
        else:
            df.columns = df.columns.get_level_values(0)
    cols = [c for c in ["High", "Low", "Close"] if c in df.columns]
    df = df[cols].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["Close"])


def fetch_symbol_cached(symbol: str, cache_dir: Path, force_refresh: bool = False) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in symbol) + ".csv"
    path = cache_dir / safe

    cached = pd.DataFrame()
    if path.exists() and not force_refresh:
        cached = pd.read_csv(path, index_col=0, parse_dates=True)
        cached.index = pd.to_datetime(cached.index).tz_localize(None).normalize()
        cached = cached.sort_index()

    try:
        period = "2y" if (cached.empty or force_refresh) else "15d"
        raw = yf.download(tickers=symbol, period=period, auto_adjust=True, progress=False, threads=False)
        fresh = _normalize_yf_close(raw, symbol)
        if not fresh.empty:
            merged = pd.concat([cached, fresh]) if not cached.empty else fresh
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
            merged.to_csv(path)
            return merged
    except Exception:
        if not cached.empty:
            return cached
        raise
    return cached


def _calc_atr_pct(df: pd.DataFrame, period: int = 14) -> Optional[float]:
    if len(df) < period + 1 or not {"High", "Low", "Close"}.issubset(df.columns):
        return None
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - df["Close"].shift(1)).abs(),
            (df["Low"] - df["Close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(period).mean().iloc[-1]
    close = df["Close"].iloc[-1]
    if pd.isna(atr) or close <= 0:
        return None
    return float(atr / close)


def analyze_index(inp: IndexReportInput, vix: Optional[float] = None, max_spread_pct: float = 2.0) -> dict:
    levels_3m = build_fib_levels("3M", inp.high_3m, inp.low_3m)
    levels_1y = build_fib_levels("1Y", inp.high_1y, inp.low_1y)
    zones = build_confluence_zones(levels_3m, levels_1y, spot=inp.spot, max_spread_pct=max_spread_pct)

    ma20 = calc_sma(inp.closes, 20)
    ma60 = calc_sma(inp.closes, 60)
    ma200 = calc_sma(inp.closes, 200)
    rsi14 = calc_rsi(inp.closes, 14)

    fallback_levels: list[tuple[str, float]] = [
        (f"{lvl.timeframe} {'回撤' if lvl.kind == 'retracement' else '擴張'} {lvl.ratio*100:.1f}%", lvl.price)
        for lvl in (levels_3m + levels_1y)
    ]
    for label, val in [("20MA", ma20), ("60MA", ma60), ("200MA", ma200)]:
        if val is not None:
            fallback_levels.append((label, val))

    sandwich = select_sandwich_zones(inp.spot, zones, fallback_levels, max_dist_pct=effective_max_dist(inp.atr_pct, vix))

    alerts = []
    for lvl in levels_3m + levels_1y:
        if lvl.price > 0:
            diff_pct = (inp.spot - lvl.price) / lvl.price * 100.0
            if abs(diff_pct) <= 0.8:
                alerts.append((lvl.timeframe, lvl.kind, lvl.ratio, lvl.price, diff_pct))
    alerts.sort(key=lambda x: abs(x[4]))

    return {
        "input": inp,
        "ma20": ma20,
        "ma60": ma60,
        "ma200": ma200,
        "rsi14": rsi14,
        "levels_3m": levels_3m,
        "levels_1y": levels_1y,
        "zones": zones,
        "sandwich": sandwich,
        "alerts": alerts,
    }


def _safe_symbol(symbol: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in symbol)


def plot_index_chart(report_date: str, analysis: dict, charts_dir: Path) -> Optional[Path]:
    inp: IndexReportInput = analysis["input"]
    closes = inp.closes
    if not closes:
        return None

    charts_dir.mkdir(parents=True, exist_ok=True)
    out_path = charts_dir / f"{report_date}_{_safe_symbol(inp.symbol)}.png"

    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=130)
    x = list(range(len(closes)))
    ax.plot(x, closes, label=f"{inp.symbol} Close", linewidth=1.8)

    if analysis["ma20"] is not None:
        ax.axhline(analysis["ma20"], linestyle="--", linewidth=1.0, label="20MA")
    if analysis["ma60"] is not None:
        ax.axhline(analysis["ma60"], linestyle=":", linewidth=1.0, label="60MA")

    fl = analysis["sandwich"]["floor"]
    ce = analysis["sandwich"]["ceiling"]
    if fl:
        if fl.zone.is_confluence:
            ax.axhspan(fl.zone.low, fl.zone.high, alpha=0.18, color="green", label=f"Floor [{fl.zone.tier}]")
        else:
            ax.axhline(fl.zone.mid, linestyle="-.", linewidth=1.0, color="green", label=f"Floor [{fl.zone.tier}]")
    if ce:
        if ce.zone.is_confluence:
            ax.axhspan(ce.zone.low, ce.zone.high, alpha=0.18, color="red", label=f"Ceiling [{ce.zone.tier}]")
        else:
            ax.axhline(ce.zone.mid, linestyle="-.", linewidth=1.0, color="red", label=f"Ceiling [{ce.zone.tier}]")

    ax.set_title(f"{inp.name} ({inp.symbol}) - {report_date}")
    ax.set_xlabel("Trading Days (recent)")
    ax.set_ylabel("Level")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _bias_str(spot: float, ma: Optional[float]) -> str:
    if ma is None or ma == 0:
        return "N/A"
    return f"{ma:,.2f} ({(spot - ma) / ma * 100.0:+.2f}%)"


def render_report(
    report_date: str,
    analyses: list[dict],
    dfs: dict[str, pd.DataFrame],
    chart_paths: Optional[dict[str, Path]] = None,
) -> str:
    chart_paths = chart_paths or {}
    lines: list[str] = [f"# 全球四大指數費波那契日報（{report_date}）", ""]

    lines.append("## 今日重點警示（距離關鍵位 ±0.8%）")
    has_alert = False
    for item in analyses:
        inp: IndexReportInput = item["input"]
        for tf, kind, ratio, price, diff_pct in item["alerts"]:
            has_alert = True
            kind_zh = "回撤" if kind == "retracement" else "擴張"
            lines.append(f"- {inp.name}｜{tf} {kind_zh} {ratio*100:.1f}%（{price:,.2f}）：收盤 {inp.spot:,.2f}，差距 {diff_pct:+.2f}%")
    if not has_alert:
        lines.append("- 無")
    lines.append("")

    lines.append("## 共振區夾層總覽（3M × 1Y 分級 T1–T4，含備援）")
    lines.append("| 指數 | 現價 | 地板 | 天花板 | 夾層寬度 |")
    lines.append("|---|---:|---|---|---:|")
    for item in analyses:
        inp = item["input"]
        fl = item["sandwich"]["floor"]
        ce = item["sandwich"]["ceiling"]
        fl_txt = f"{fl.zone.low:,.2f}–{fl.zone.high:,.2f} [{fl.zone.tier}]" if fl else "—"
        ce_txt = f"{ce.zone.low:,.2f}–{ce.zone.high:,.2f} [{ce.zone.tier}]" if ce else "—"
        if fl and ce and fl.zone.is_confluence and ce.zone.is_confluence and fl.zone.high > 0:
            width_txt = f"{(ce.zone.low - fl.zone.high) / fl.zone.high * 100.0:.2f}%"
        else:
            width_txt = "—"
        lines.append(f"| {inp.name} | {inp.spot:,.2f} | {fl_txt} | {ce_txt} | {width_txt} |")
    lines.append("")

    lines.append("## 宏觀溫度計")
    lines.append("| 指標 | 最新值 | 5日變化 | 20MA 乖離 | 狀態 |")
    lines.append("|---|---:|---:|---:|---|")
    vix_spot: Optional[float] = None
    for name, sym, unit in MACRO_SPECS:
        s = dfs[sym]["Close"].dropna()
        val = float(s.iloc[-1])
        if sym == "^VIX":
            vix_spot = val
        chg_5d = float((s.iloc[-1] - s.iloc[-6]) / s.iloc[-6] * 100.0) if len(s) > 5 and s.iloc[-6] != 0 else 0.0
        ma20 = float(s.rolling(20).mean().iloc[-1]) if len(s) >= 20 else val
        bias = float((val - ma20) / ma20 * 100.0) if ma20 != 0 else 0.0
        status = "高於 20MA" if bias > 1.0 else ("低於 20MA" if bias < -1.0 else "中性")
        lines.append(f"| {name} | {val:,.2f}{unit} | {chg_5d:+.2f}% | {bias:+.2f}% | {status} |")
    lines.append("")

    spx_item = next((a for a in analyses if a["input"].symbol == "^GSPC"), None)
    if vix_spot is not None and spx_item is not None:
        spx_spot = spx_item["input"].spot
        lines.append(f"## VIX 隱含波動區間（以 S&P 500 {spx_spot:,.2f}、VIX {vix_spot:.2f} 估算）")
        lines.append("| 週期 | 預期幅度 (±1σ) | 下緣支撐 | 上緣壓力 |")
        lines.append("|---|---:|---:|---:|")
        for label, frac in [("單日 (1D)", 1 / 252), ("單週 (1W)", 5 / 252), ("單月 (1M)", 21 / 252)]:
            sigma = (vix_spot / 100.0) * math.sqrt(frac)
            lines.append(f"| {label} | ±{sigma*100:.2f}% | {spx_spot*(1-sigma):,.2f} | {spx_spot*(1+sigma):,.2f} |")
        lines.append("")

    aligned = pd.DataFrame(
        {
            "SOX": dfs["^SOX"]["Close"],
            "IXIC": dfs["^IXIC"]["Close"],
            "GSPC": dfs["^GSPC"]["Close"],
        }
    ).sort_index().ffill(limit=3).dropna()
    if not aligned.empty:
        lines.append("## 板塊相對強弱（20 日動能與背離）")
        lines.append("| 比率 | 最新比值 | 20日變化 | 20MA 乖離 | 狀態 |")
        lines.append("|---|---:|---:|---:|---|")
        for label, col in [("費半相對標普 (^SOX/^GSPC)", "SOX"), ("那指相對標普 (^IXIC/^GSPC)", "IXIC")]:
            ratio_s = (aligned[col] / aligned["GSPC"]).replace([np.inf, -np.inf], np.nan).dropna()
            val = float(ratio_s.iloc[-1])
            chg_20 = float((ratio_s.iloc[-1] - ratio_s.iloc[-21]) / ratio_s.iloc[-21] * 100.0) if len(ratio_s) > 20 and ratio_s.iloc[-21] != 0 else 0.0
            ma20 = float(ratio_s.rolling(20).mean().iloc[-1]) if len(ratio_s) >= 20 else val
            bias = float((val - ma20) / ma20 * 100.0) if ma20 != 0 else 0.0
            status = "高於 20MA" if bias > 0.5 else ("低於 20MA" if bias < -0.5 else "中性")
            lines.append(f"| {label} | {val:.4f} | {chg_20:+.2f}% | {bias:+.2f}% | {status} |")
        lines.append("")

    for item in analyses:
        inp = item["input"]
        rsi_txt = f"{item['rsi14']:.1f}" if item["rsi14"] is not None else "N/A"
        lines.append(f"## {inp.name} ({inp.symbol})")
        lines.append(
            f"- 最新收盤：{inp.spot:,.2f}（資料日 {inp.as_of_date}）｜"
            f"20MA {_bias_str(inp.spot, item['ma20'])} / "
            f"60MA {_bias_str(inp.spot, item['ma60'])} / "
            f"200MA {_bias_str(inp.spot, item['ma200'])}｜RSI(14) {rsi_txt}"
        )
        fl = item["sandwich"]["floor"]
        ce = item["sandwich"]["ceiling"]
        fl_txt = f"{fl.zone.low:,.2f}–{fl.zone.high:,.2f} ({fl.zone.label}, {fl.zone.tier}, {fl.mode})" if fl else "無"
        ce_txt = f"{ce.zone.low:,.2f}–{ce.zone.high:,.2f} ({ce.zone.label}, {ce.zone.tier}, {ce.mode})" if ce else "無"
        lines.append(f"- 夾層定位：地板 {fl_txt} ← [現價 {inp.spot:,.2f}] → 天花板 {ce_txt}")
        if item["zones"]:
            top_txt = "；".join(f"{z.label} [{z.tier} {z.score:.1f}分, 價差 {z.spread_pct:.2f}%]" for z in item["zones"][:5])
            lines.append(f"- 前 5 共振帶：{top_txt}")
        chart_path = chart_paths.get(inp.symbol)
        if chart_path is not None:
            lines.append(f"![{inp.name}](charts/{chart_path.name})")
        lines.append("")

    return "\n".join(lines).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--out-dir", default="reports")
    parser.add_argument("--force-refresh", action="store_true")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    charts_dir = out_dir / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    dfs: dict[str, pd.DataFrame] = {}
    for _, sym in INDEX_SPECS:
        dfs[sym] = fetch_symbol_cached(sym, cache_dir, force_refresh=args.force_refresh)
    for _, sym, _ in MACRO_SPECS:
        dfs[sym] = fetch_symbol_cached(sym, cache_dir, force_refresh=args.force_refresh)

    vix_s = dfs["^VIX"]["Close"].dropna()
    vix_spot = float(vix_s.iloc[-1]) if not vix_s.empty else None

    analyses: list[dict] = []
    latest_dates: list[pd.Timestamp] = []
    for name, sym in INDEX_SPECS:
        df = dfs[sym]
        closes = df["Close"].dropna()
        last_dt = closes.index[-1]
        latest_dates.append(last_dt)
        win_3m = df.iloc[-63:] if len(df) >= 63 else df
        win_1y = df.iloc[-252:] if len(df) >= 252 else df

        inp = IndexReportInput(
            name=name,
            symbol=sym,
            spot=float(closes.iloc[-1]),
            as_of_date=last_dt.strftime("%Y-%m-%d"),
            closes=[float(x) for x in closes.tail(260).tolist()],
            high_3m=float(win_3m["High"].max() if "High" in win_3m else win_3m["Close"].max()),
            low_3m=float(win_3m["Low"].min() if "Low" in win_3m else win_3m["Close"].min()),
            high_1y=float(win_1y["High"].max() if "High" in win_1y else win_1y["Close"].max()),
            low_1y=float(win_1y["Low"].min() if "Low" in win_1y else win_1y["Close"].min()),
            atr_pct=_calc_atr_pct(df),
        )
        analyses.append(analyze_index(inp, vix=vix_spot))

    report_date = max(latest_dates).strftime("%Y-%m-%d") if latest_dates else "unknown"
    chart_paths: dict[str, Path] = {}
    for item in analyses:
        p = plot_index_chart(report_date, item, charts_dir)
        if p is not None:
            chart_paths[item["input"].symbol] = p

    report = render_report(report_date, analyses, dfs, chart_paths=chart_paths)
    out_path = out_dir / f"{report_date}.md"
    out_path.write_text(report, encoding="utf-8")
    print(f"Wrote {out_path} and {len(chart_paths)} charts")


if __name__ == "__main__":
    main()