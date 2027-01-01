from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional

RETRACEMENT_RATIOS: tuple[float, ...] = (0.236, 0.382, 0.500, 0.618, 0.786)
EXTENSION_RATIOS: tuple[float, ...] = (1.000, 1.272, 1.618, 2.000, 2.618)
KEY_CONFLUENCE_RATIOS: set[float] = {0.382, 0.500, 0.618, 1.618}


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
class MacroMetric:
    name: str
    value: float
    change_5d_pct: float
    bias_20ma_pct: float
    status: str
    unit: str = ""


@dataclass
class RelativeStrengthMetric:
    name: str
    ratio: float
    change_20d_pct: float
    bias_20ma_pct: float
    status: str


@dataclass
class IndexReportInput:
    name: str
    symbol: str
    spot: float
    as_of_date: str
    closes: list[float]                 # 由舊到新排列，至少 20 根；有 200+ 根可算完整 MA
    high_3m: float
    low_3m: float
    high_1y: float
    low_1y: float
    atr_pct: Optional[float] = None


def calc_sma(values: list[float], period: int) -> Optional[float]:
    if len(values) < period or period <= 0:
        return None
    return sum(values[-period:]) / period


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
    return 100.0 - (100.0 / (1.0 + rs))


def build_fib_levels(
    timeframe: str,
    swing_high: float,
    swing_low: float,
) -> list[FibLevel]:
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
    label = f"3M {lvl_3m.ratio * 100:.1f}% × 1Y {lvl_1y.ratio * 100:.1f}%"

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
            zone = score_confluence(
                l3,
                l1,
                spot=spot,
                max_spread_pct=max_spread_pct,
                spread_mode=spread_mode,
            )
            if zone is not None:
                zones.append(zone)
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

        # 1. 優先：回撤型共振且在距離上限內（先看 T1/T2，再看全部）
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

        # 2. 次選：任一共振（含擴張）但必須在距離上限內
        near_any = [(d, z) for d, z in candidates if d <= max_dist_pct]
        if near_any:
            d, z = min(near_any, key=lambda x: (x[0], -x[1].score))
            mode = "confluence_extension" if z.kind == "extension" else "confluence_retracement"
            return SandwichSlot(zone=z, dist_pct=d, mode=mode)

        # 3. 退回：單一費波那契位或均線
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
            return SandwichSlot(
                zone=fb_zone,
                dist_pct=d,
                mode="fallback" if near_fb else "fallback_far",
            )

        return None

    return {"floor": pick("below"), "ceiling": pick("above")}


def calc_vix_implied_bands(spot: float, vix: float) -> list[tuple[str, float, float, float]]:
    horizons = [
        ("單日 (1D)", 1.0 / 252.0),
        ("單週 (1W)", 5.0 / 252.0),
        ("單月 (1M)", 21.0 / 252.0),
    ]
    rows: list[tuple[str, float, float, float]] = []
    for label, frac in horizons:
        sigma_pct = (vix / 100.0) * math.sqrt(frac)
        rows.append((label, sigma_pct * 100.0, spot * (1.0 - sigma_pct), spot * (1.0 + sigma_pct)))
    return rows


def analyze_index(
    inp: IndexReportInput,
    vix: Optional[float] = None,
    max_spread_pct: float = 2.0,
    spread_mode: str = "mid",
) -> dict:
    levels_3m = build_fib_levels("3M", inp.high_3m, inp.low_3m)
    levels_1y = build_fib_levels("1Y", inp.high_1y, inp.low_1y)
    zones = build_confluence_zones(
        levels_3m,
        levels_1y,
        spot=inp.spot,
        max_spread_pct=max_spread_pct,
        spread_mode=spread_mode,
    )

    ma20 = calc_sma(inp.closes, 20)
    ma60 = calc_sma(inp.closes, 60)
    ma200 = calc_sma(inp.closes, 200)
    rsi14 = calc_rsi(inp.closes, 14)

    fallback_levels: list[tuple[str, float]] = [
        (f"{lvl.timeframe} {lvl.kind[:3]} {lvl.ratio * 100:.1f}%", lvl.price)
        for lvl in (levels_3m + levels_1y)
    ]
    for label, val in [("20MA", ma20), ("60MA", ma60), ("200MA", ma200)]:
        if val is not None:
            fallback_levels.append((label, val))

    max_dist = effective_max_dist(inp.atr_pct, vix)
    sandwich = select_sandwich_zones(inp.spot, zones, fallback_levels, max_dist_pct=max_dist)

    alerts: list[tuple[str, str, float, float, float]] = []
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


def _fmt_bias(spot: float, ma: Optional[float]) -> str:
    if ma is None:
        return "N/A"
    pct = (spot - ma) / ma * 100.0
    return f"{ma:,.2f} ({pct:+.2f}%)"


def render_daily_report(
    report_date: str,
    analyses: list[dict],
    macros: Iterable[MacroMetric] = (),
    rel_strength: Iterable[RelativeStrengthMetric] = (),
    vix_spot: Optional[float] = None,
    spx_spot: Optional[float] = None,
) -> str:
    lines: list[str] = [f"# 全球四大指數費波那契日報（{report_date}）", ""]

    lines.append("## 今日重點警示（距離關鍵位 ±0.8%）")
    any_alert = False
    for item in analyses:
        inp: IndexReportInput = item["input"]
        for tf, kind, ratio, price, diff_pct in item["alerts"]:
            any_alert = True
            kind_zh = "回撤" if kind == "retracement" else "擴張"
            lines.append(
                f"- {inp.name}｜{tf} {kind_zh} {ratio * 100:.1f}%（{price:,.2f}）："
                f"收盤 {inp.spot:,.2f}，差距 {diff_pct:+.2f}%"
            )
    if not any_alert:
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
            width_pct = (ce.zone.low - fl.zone.high) / fl.zone.high * 100.0
            width_txt = f"{width_pct:.2f}%"
        else:
            width_txt = "—"
        lines.append(f"| {inp.name} | {inp.spot:,.2f} | {fl_txt} | {ce_txt} | {width_txt} |")
    lines.append("")

    macro_list = list(macros)
    if macro_list:
        lines.append("## 宏觀溫度計")
        lines.append("| 指標 | 最新值 | 5日變化 | 20MA 乖離 | 狀態 |")
        lines.append("|---|---:|---:|---:|---|")
        for m in macro_list:
            lines.append(
                f"| {m.name} | {m.value:,.2f}{m.unit} | {m.change_5d_pct:+.2f}% | "
                f"{m.bias_20ma_pct:+.2f}% | {m.status} |"
            )
        lines.append("")

    if vix_spot is not None and spx_spot is not None:
        lines.append(f"## VIX 隱含波動區間（S&P 500 {spx_spot:,.2f}、VIX {vix_spot:.2f}）")
        lines.append("| 週期 | 預期幅度 (±1σ) | 下緣支撐 | 上緣壓力 |")
        lines.append("|---|---:|---:|---:|")
        for label, sigma_pct, lo, hi in calc_vix_implied_bands(spx_spot, vix_spot):
            lines.append(f"| {label} | ±{sigma_pct:.2f}% | {lo:,.2f} | {hi:,.2f} |")
        lines.append("")

    rs_list = list(rel_strength)
    if rs_list:
        lines.append("## 板塊相對強弱")
        lines.append("| 比率 | 最新比值 | 20日變化 | 20MA 乖離 | 狀態 |")
        lines.append("|---|---:|---:|---:|---|")
        for r in rs_list:
            lines.append(
                f"| {r.name} | {r.ratio:.4f} | {r.change_20d_pct:+.2f}% | "
                f"{r.bias_20ma_pct:+.2f}% | {r.status} |"
            )
        lines.append("")

    for item in analyses:
        inp = item["input"]
        rsi_txt = f"{item['rsi14']:.1f}" if item["rsi14"] is not None else "N/A"
        lines.append(f"## {inp.name} ({inp.symbol})")
        lines.append(
            f"- 最新收盤：{inp.spot:,.2f}（資料日 {inp.as_of_date}）｜"
            f"20MA {_fmt_bias(inp.spot, item['ma20'])} / "
            f"60MA {_fmt_bias(inp.spot, item['ma60'])} / "
            f"200MA {_fmt_bias(inp.spot, item['ma200'])}｜RSI(14) {rsi_txt}"
        )
        fl = item["sandwich"]["floor"]
        ce = item["sandwich"]["ceiling"]
        fl_desc = (
            f"{fl.zone.low:,.2f}–{fl.zone.high:,.2f} ({fl.zone.label}, {fl.zone.tier}, {fl.mode})"
            if fl
            else "無"
        )
        ce_desc = (
            f"{ce.zone.low:,.2f}–{ce.zone.high:,.2f} ({ce.zone.label}, {ce.zone.tier}, {ce.mode})"
            if ce
            else "無"
        )
        lines.append(f"- 夾層定位：地板 {fl_desc} ← [現價 {inp.spot:,.2f}] → 天花板 {ce_desc}")
        top_zones = item["zones"][:5]
        if top_zones:
            z_txt = "；".join(
                f"{z.label} [{z.tier} {z.score:.1f}分, 價差 {z.spread_pct:.2f}%]"
                for z in top_zones
            )
            lines.append(f"- 前 5 共振帶：{z_txt}")
        lines.append("")

    return "\n".join(lines).strip()


if __name__ == "__main__":
    sox = IndexReportInput(
        name="費城半導體",
        symbol="^SOX",
        spot=9339.92,
        as_of_date="2026-12-31",
        closes=[11112.94] * 140 + [10195.07] * 40 + [9480.30] * 19 + [9339.92],
        high_3m=13349.96,
        low_3m=8129.24,
        high_1y=14655.29,
        low_1y=7082.65,
        atr_pct=0.032,
    )
    sox_analysis = analyze_index(sox, vix=17.69)
    print(
        render_daily_report(
            report_date="2027-01-01",
            analyses=[sox_analysis],
            vix_spot=17.69,
            spx_spot=7265.61,
        )
    )