import argparse
import datetime as dt
import os
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from macro_vix import build_macro_and_vix_section

plt.rcParams["font.sans-serif"] = [
    "Microsoft JhengHei",
    "PingFang TC",
    "Noto Sans CJK TC",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

INDICES = [
    {"name": "加權股價指數", "symbol": "^TWII", "url": "https://invest.cnyes.com/index/TWS/TSE01"},
    {"name": "NASDAQ", "symbol": "^IXIC", "url": "https://invest.cnyes.com/index/GI/IXIC"},
    {"name": "S&P 500", "symbol": "^GSPC", "url": "https://invest.cnyes.com/index/GI/INX"},
    {"name": "費城半導體", "symbol": "^SOX", "url": "https://invest.cnyes.com/index/GI/SOX"},
]

WINDOWS = [("3M", 63), ("1Y", None)]
RETRACE_RATIOS = [0.236, 0.382, 0.5, 0.618, 0.786]
EXT_RATIOS = [1.0, 1.272, 1.618, 2.0, 2.618]
KEY_CONFLUENCE_RATIOS = {0.382, 0.5, 0.618, 1.618}

RETRACE_COLORS = {
    0.236: "#94a3b8",
    0.382: "#38bdf8",
    0.5: "#f59e0b",
    0.618: "#ef4444",
    0.786: "#a855f7",
}
EXT_COLORS = {
    1.0: "#059669",
    1.272: "#10b981",
    1.618: "#0d9488",
    2.0: "#0284c7",
    2.618: "#4f46e5",
}

ALERT_THRESHOLD_PCT = 0.8           # 收盤距關鍵位 ±0.8% 內列入警示
CONFLUENCE_THRESHOLD_PCT = 1.0      # 報告標題顯示用核心門檻
CONFLUENCE_MAX_GAP_PCT = 2.0        # 分級共振上限（0–2.0% -> T1–T4）
CONFLUENCE_TOP_N = 3                # 每個指數的「回撤支撐」與「擴張目標」各取前 3 筆
DEFAULT_MAX_ZONE_DIST_PCT = 0.20    # 夾層地板/天花板距離現價上限（20%）
MIN_VALID_INDICES = 2               # 至少成功抓取 2 檔才覆蓋 README.md
REL_DIVERGENCE_PCT = -3.0           # 相對強弱 20 日跌幅達此門檻且大盤近 20 日高檔時警示


def get_scalar(val) -> float:
    return float(val.iloc[0]) if hasattr(val, "iloc") else float(val)


def sanitize_filename(symbol: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", symbol)


def normalize_df(df: pd.DataFrame, symbol: str | None = None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        if symbol and symbol in out.columns.get_level_values(-1):
            out = out.xs(symbol, axis=1, level=-1)
        elif symbol and symbol in out.columns.get_level_values(0):
            out = out[symbol]
        else:
            out.columns = out.columns.get_level_values(0)
    out.index = pd.to_datetime(out.index).tz_localize(None).normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out.dropna(subset=["Close"])


def fetch_history(symbol: str, cache_dir: str | None = None, force_refresh: bool = False) -> pd.DataFrame:
    cache_path = None
    cached = pd.DataFrame()
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, f"{sanitize_filename(symbol)}.csv")
        if os.path.exists(cache_path) and not force_refresh:
            cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            cached.index = pd.to_datetime(cached.index).tz_localize(None).normalize()
            cached = cached.sort_index()

    start_date = (dt.date.today() - dt.timedelta(days=30 if (not cached.empty and not force_refresh) else 600)).isoformat()
    try:
        raw = yf.download(
            symbol,
            start=start_date,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        fresh = normalize_df(raw, symbol)
    except Exception:
        fresh = pd.DataFrame()

    if fresh.empty and cached.empty:
        try:
            fallback = yf.download(
                symbol,
                period="1y",
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            fresh = normalize_df(fallback, symbol)
        except Exception:
            fresh = pd.DataFrame()

    if not fresh.empty:
        merged = pd.concat([cached, fresh]) if not cached.empty else fresh
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        if cache_path:
            merged.to_csv(cache_path)
        return merged

    return cached


def calc_rsi(closes: pd.Series, period: int = 14) -> float | None:
    delta = closes.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0))
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    if len(avg_gain) == 0 or pd.isna(avg_gain.iloc[-1]) or pd.isna(avg_loss.iloc[-1]):
        return None
    if avg_loss.iloc[-1] == 0:
        return 100.0
    rs = avg_gain.iloc[-1] / avg_loss.iloc[-1]
    return float(100.0 - (100.0 / (1.0 + rs)))


def calc_ma_bias(closes: pd.Series, close: float) -> dict:
    result = {}
    for w in (20, 60, 200):
        if len(closes) >= w:
            ma = float(closes.rolling(w).mean().iloc[-1])
            bias = ((close - ma) / ma) * 100 if ma else 0.0
            result[w] = (ma, bias)
        else:
            result[w] = (None, None)
    return result


def calc_window_levels(sub_df: pd.DataFrame) -> dict:
    high = get_scalar(sub_df["High"].max())
    low = get_scalar(sub_df["Low"].min())
    diff = high - low
    return {
        "high": high,
        "low": low,
        "diff": diff,
        "retrace": {r: high - diff * r for r in RETRACE_RATIOS},
        "ext": {r: low + diff * r for r in EXT_RATIOS},
    }


def collect_all_levels(window_data: dict, mode: str = "all") -> list[tuple[str, str, float, float]]:
    items = []
    if mode in ("all", "retrace"):
        for r, lvl in window_data["retrace"].items():
            items.append(("回撤", f"{r*100:.1f}%", lvl, r))
    if mode in ("all", "ext"):
        for r, lvl in window_data["ext"].items():
            items.append(("擴張", f"{r:.3f}", lvl, r))
    return items


def find_nearest_level(close: float, window_data: dict, mode: str = "all") -> dict:
    candidates = collect_all_levels(window_data, mode=mode)
    best_kind, best_label, best_lvl, _ = min(candidates, key=lambda x: abs(close - x[2]))
    diff_pct = ((close - best_lvl) / best_lvl) * 100 if best_lvl else 0.0
    return {
        "kind": best_kind,
        "label": best_label,
        "level": best_lvl,
        "diff_pct": diff_pct,
        "direction": "高於" if diff_pct >= 0 else "低於",
    }


def find_alerts(name: str, close: float, w3: dict, w1: dict) -> list[str]:
    alerts = []
    for win_label, w_data in [("3M", w3), ("1Y", w1)]:
        for kind, lbl, lvl, _ in collect_all_levels(w_data, mode="all"):
            diff_pct = ((close - lvl) / lvl) * 100 if lvl else 0.0
            if abs(diff_pct) <= ALERT_THRESHOLD_PCT:
                alerts.append(
                    f"- **{name}**｜{win_label} {kind} {lbl}（`{lvl:,.2f}`）：收盤 `{close:,.2f}`，差距 **`{diff_pct:+.2f}%`**"
                )
    return alerts


def score_confluence_zone(v3: float, v1: float, r3: float, r1: float, k3: str, k1: str, close: float) -> dict | None:
    mid = (v3 + v1) / 2
    gap_pct = abs(v3 - v1) / mid * 100 if mid else 999.0
    if gap_pct > CONFLUENCE_MAX_GAP_PCT:
        return None

    if gap_pct <= 0.5:
        tier, base = "T1", 100.0 - (gap_pct / 0.5) * 10.0
    elif gap_pct <= 1.0:
        tier, base = "T2", 89.0 - ((gap_pct - 0.5) / 0.5) * 14.0
    elif gap_pct <= 1.5:
        tier, base = "T3", 74.0 - ((gap_pct - 1.0) / 0.5) * 19.0
    else:
        tier, base = "T4", 54.0 - ((gap_pct - 1.5) / 0.5) * 19.0

    same_kind = (k3 == k1)
    bonus = 0.0
    if same_kind:
        bonus += 5.0
    if r3 in KEY_CONFLUENCE_RATIOS and r1 in KEY_CONFLUENCE_RATIOS:
        bonus += 4.0

    dist_pct = abs(mid - close) / close * 100 if close else 999.0
    if dist_pct <= 5.0:
        bonus += 4.0
    elif dist_pct <= 15.0:
        bonus += 2.0

    cap = {"T1": 100.0, "T2": 92.0, "T3": 76.0, "T4": 58.0}[tier]
    score = min(cap, round(base + bonus, 2))

    return {
        "low": min(v3, v1),
        "high": max(v3, v1),
        "mid": mid,
        "gap_pct": gap_pct,
        "tier": tier,
        "score": score,
        "k3": k3,
        "lbl3": f"{r3*100:.1f}%" if k3 == "回撤" else f"{r3:.3f}",
        "v3": v3,
        "k1": k1,
        "lbl1": f"{r1*100:.1f}%" if k1 == "回撤" else f"{r1:.3f}",
        "v1": v1,
        "is_retrace": (k3 == "回撤" and k1 == "回撤"),
        "is_confluence": True,
    }


def _pick_sandwich_bound(
    direction: str,
    close: float,
    all_zones: list[dict],
    fallback_levels: list[tuple[str, float]],
    max_dist_pct: float = DEFAULT_MAX_ZONE_DIST_PCT,
) -> dict | None:
    def edge_dist(z: dict) -> float:
        ref = z["high"] if direction == "below" else z["low"]
        return abs(ref - close) / close if close else 999.0

    cands = [z for z in all_zones if (z["high"] < close if direction == "below" else z["low"] > close)]

    # 1. 優先：同型態回撤共振（先 T1/T2，再全部）且在距離上限內
    ret_core = [z for z in cands if z["is_retrace"] and z["tier"] in ("T1", "T2") and edge_dist(z) <= max_dist_pct]
    if ret_core:
        return min(ret_core, key=lambda z: (edge_dist(z), -z["score"]))

    ret_any = [z for z in cands if z["is_retrace"] and edge_dist(z) <= max_dist_pct]
    if ret_any:
        return min(ret_any, key=lambda z: (edge_dist(z), -z["score"]))

    # 2. 次選：任一共振（含擴張），但必須在距離上限內
    near_any = [z for z in cands if edge_dist(z) <= max_dist_pct]
    if near_any:
        return min(near_any, key=lambda z: (edge_dist(z), -z["score"]))

    # 3. 退回：單一費波那契位或均線備援
    fb = []
    for lbl, val in fallback_levels:
        if (direction == "below" and val < close) or (direction == "above" and val > close):
            fb.append((abs(val - close) / close if close else 999.0, lbl, val))
    if not fb:
        return None
    near_fb = [x for x in fb if x[0] <= max_dist_pct]
    dist, lbl, val = min(near_fb or fb, key=lambda x: x[0])
    return {
        "low": val,
        "high": val,
        "mid": val,
        "gap_pct": 0.0,
        "tier": "FB",
        "score": 0.0,
        "k3": "備援",
        "lbl3": lbl,
        "v3": val,
        "k1": "備援",
        "lbl1": lbl,
        "v1": val,
        "is_retrace": False,
        "is_confluence": False,
        "fallback_label": lbl,
        "fallback_dist_pct": dist,
    }


def _format_zone_brief(zone: dict) -> str:
    if not zone.get("is_confluence", True):
        return f"`{zone['low']:,.2f}` [FB: {zone.get('fallback_label', '備援')}]"
    return (
        f"`{zone['low']:,.2f}–{zone['high']:,.2f}` [{zone['tier']}] "
        f"(3M {zone['k3']} {zone['lbl3']} × 1Y {zone['k1']} {zone['lbl1']}, 價差 `{zone['gap_pct']:.2f}%`)"
    )


def analyze_confluence_sandwich(
    name: str,
    close: float,
    w3: dict,
    w1: dict,
    ma_info: dict | None = None,
    top_n: int = CONFLUENCE_TOP_N,
) -> dict:
    l3 = collect_all_levels(w3, mode="all")
    l1 = collect_all_levels(w1, mode="all")

    all_zones = []
    retrace_zones = []
    ext_zones = []

    for k3, lbl3, v3, r3 in l3:
        for k1, lbl1, v1, r1 in l1:
            if k3 == "擴張" and lbl3 == "1.000" and k1 == "擴張" and lbl1 == "1.000":
                continue
            z = score_confluence_zone(v3, v1, r3, r1, k3, k1, close)
            if z is None:
                continue
            all_zones.append(z)
            if z["is_retrace"]:
                retrace_zones.append(z)
            else:
                ext_zones.append(z)

    fallback_levels = [(f"3M {k} {lbl}", v) for k, lbl, v, _ in l3] + [(f"1Y {k} {lbl}", v) for k, lbl, v, _ in l1]
    if ma_info:
        for w in (20, 60, 200):
            ma_val, _ = ma_info.get(w, (None, None))
            if ma_val is not None:
                fallback_levels.append((f"{w}MA", ma_val))

    inside = [z for z in all_zones if z["low"] <= close <= z["high"]]
    floor_z = _pick_sandwich_bound("below", close, all_zones, fallback_levels)
    ceiling_z = _pick_sandwich_bound("above", close, all_zones, fallback_levels)

    if inside:
        in_z = inside[0]
        state_str = f"📍 區間內 `{in_z['low']:,.2f}–{in_z['high']:,.2f}` [{in_z['tier']}]"
    elif floor_z and ceiling_z:
        if floor_z["is_confluence"] and ceiling_z["is_confluence"]:
            state_str = "夾層中"
        else:
            state_str = "夾層中（含備援）"
    elif floor_z:
        state_str = "高於最上層共振"
    elif ceiling_z:
        state_str = "低於最下層共振"
    else:
        state_str = "無共振帶"

    floor_str = (
        f"`{floor_z['low']:,.2f}–{floor_z['high']:,.2f}` [{floor_z['tier']}]"
        if floor_z and floor_z["is_confluence"]
        else (f"`{floor_z['low']:,.2f}` [FB]" if floor_z else "—")
    )
    ceiling_str = (
        f"`{ceiling_z['low']:,.2f}–{ceiling_z['high']:,.2f}` [{ceiling_z['tier']}]"
        if ceiling_z and ceiling_z["is_confluence"]
        else (f"`{ceiling_z['high']:,.2f}` [FB]" if ceiling_z else "—")
    )
    if floor_z and ceiling_z and floor_z["is_confluence"] and ceiling_z["is_confluence"] and close:
        span_pct = ((ceiling_z["low"] - floor_z["high"]) / close) * 100
        span_str = f"`{span_pct:.2f}%`"
    else:
        span_str = "—"

    summary_row = (
        f"| {name} | `{close:,.2f}` | {state_str} | {floor_str} | {ceiling_str} | {span_str} |"
    )

    if not all_zones and not floor_z and not ceiling_z:
        return {"summary_row": summary_row, "markdown": None}

    parts = []
    if inside:
        inside_txt = "、".join(_format_zone_brief(z) for z in inside[:2])
        parts.append(f"📍 **正位於共振帶內**：{inside_txt}")

    if floor_z and ceiling_z:
        dn_pct = ((close - floor_z["high"]) / close) * 100 if close else 0.0
        up_pct = ((ceiling_z["low"] - close) / close) * 100 if close else 0.0
        if floor_z["is_confluence"] and ceiling_z["is_confluence"] and close:
            span_pct = ((ceiling_z["low"] - floor_z["high"]) / close) * 100
            mid_txt = f"**[現價 `{close:,.2f}`，夾層寬 `{span_pct:.2f}%`]**"
        else:
            mid_txt = f"**[現價 `{close:,.2f}`]**"
        parts.append(
            f"地板 {_format_zone_brief(floor_z)}（下緣 `-{dn_pct:.2f}%`）"
            f" ← {mid_txt} → "
            f"天花板 {_format_zone_brief(ceiling_z)}（上緣 `+{up_pct:.2f}%`）"
        )
    elif floor_z:
        dn_pct = ((close - floor_z["high"]) / close) * 100 if close else 0.0
        parts.append(
            f"地板 {_format_zone_brief(floor_z)}（下緣 `-{dn_pct:.2f}%`） ← **[現價 `{close:,.2f}`]** → 上方無參考位"
        )
    elif ceiling_z:
        up_pct = ((ceiling_z["low"] - close) / close) * 100 if close else 0.0
        parts.append(
            f"下方無參考位 ← **[現價 `{close:,.2f}`]** → 天花板 {_format_zone_brief(ceiling_z)}（上緣 `+{up_pct:.2f}%`）"
        )

    lines = [
        f"### {name}（現價 `{close:,.2f}`）",
        "- **現價夾層定位**：" + " ｜ ".join(parts),
    ]

    retrace_zones.sort(key=lambda z: (-z["score"], z["gap_pct"]))
    ext_zones.sort(key=lambda z: (-z["score"], z["gap_pct"]))

    if retrace_zones:
        lines.append("- **回撤支撐（3M × 1Y，分級 T1–T4）**")
        for z in retrace_zones[:top_n]:
            if close > z["high"]:
                pos = f"現價下方（距 `{((close - z['mid']) / z['mid']) * 100:+.2f}%`）"
            elif close < z["low"]:
                pos = f"現價上方（距 `{((close - z['mid']) / z['mid']) * 100:+.2f}%`）"
            else:
                pos = "📍 **現價位於區間內**"
            lines.append(
                f"  - [{z['tier']} {z['score']:.1f}分] 3M {z['k3']} {z['lbl3']} (`{z['v3']:,.2f}`) × 1Y {z['k1']} {z['lbl1']} (`{z['v1']:,.2f}`)｜價差 **`{z['gap_pct']:.2f}%`**｜{pos}"
            )

    if ext_zones:
        lines.append("- **擴張目標（3M × 1Y，分級 T1–T4）**")
        for z in ext_zones[:top_n]:
            if close > z["high"]:
                pos = f"現價下方（距 `{((close - z['mid']) / z['mid']) * 100:+.2f}%`）"
            elif close < z["low"]:
                pos = f"現價上方（距 `{((close - z['mid']) / z['mid']) * 100:+.2f}%`）"
            else:
                pos = "📍 **現價位於區間內**"
            lines.append(
                f"  - [{z['tier']} {z['score']:.1f}分] 3M {z['k3']} {z['lbl3']} (`{z['v3']:,.2f}`) × 1Y {z['k1']} {z['lbl1']} (`{z['v1']:,.2f}`)｜價差 **`{z['gap_pct']:.2f}%`**｜{pos}"
            )

    return {"summary_row": summary_row, "markdown": "\n".join(lines)}


def build_relative_strength_section(closes_map: dict[str, pd.Series]) -> tuple[str, list[str]]:
    base_sym = "^GSPC"
    if base_sym not in closes_map or len(closes_map[base_sym]) < 25:
        return "", []

    base_closes = closes_map[base_sym]
    base_20d_high = float(base_closes.tail(20).max())
    base_latest = float(base_closes.iloc[-1])
    base_near_high = base_latest >= base_20d_high * 0.995

    pairs = [
        ("費半相對標普", "^SOX", "^GSPC"),
        ("那指相對標普", "^IXIC", "^GSPC"),
    ]

    rows = []
    alerts = []

    for label, num_sym, den_sym in pairs:
        num_s = closes_map.get(num_sym)
        den_s = closes_map.get(den_sym)
        if num_s is None or den_s is None:
            rows.append(f"| {label} (`{num_sym}/{den_sym}`) | N/A | N/A | N/A | 資料不足 |")
            continue

        aligned = pd.concat(
            [num_s.rename("num"), den_s.rename("den")],
            axis=1,
            join="inner",
        ).dropna()
        if len(aligned) < 25:
            rows.append(f"| {label} (`{num_sym}/{den_sym}`) | N/A | N/A | N/A | 資料不足 |")
            continue

        ratio = aligned["num"] / aligned["den"]
        latest_r = float(ratio.iloc[-1])
        prev_20d_r = float(ratio.iloc[-21])
        chg_20d_pct = ((latest_r - prev_20d_r) / prev_20d_r * 100) if prev_20d_r else 0.0

        ma20_r = float(ratio.rolling(20).mean().iloc[-1])
        bias_20d_pct = ((latest_r - ma20_r) / ma20_r * 100) if ma20_r else 0.0

        status = "中性"
        if chg_20d_pct <= REL_DIVERGENCE_PCT and base_near_high:
            status = "⚠️ 強弱背離"
            alerts.append(
                f"- **動能背離**｜{base_sym} 處於 20 日高檔，但 `{num_sym}/{den_sym}` 20 日 `{chg_20d_pct:+.2f}%`（領先指標轉弱）"
            )
        elif chg_20d_pct >= abs(REL_DIVERGENCE_PCT):
            status = "強勢領漲"
        elif chg_20d_pct <= REL_DIVERGENCE_PCT:
            status = "明顯落後"
        else:
            status = "高於 20MA" if bias_20d_pct >= 0 else "低於 20MA"

        rows.append(
            f"| {label} (`{num_sym}/{den_sym}`) | `{latest_r:.4f}` | `{chg_20d_pct:+.2f}%` | `{bias_20d_pct:+.2f}%` | {status} |"
        )

    if not rows:
        return "", []

    lines = [
        "## 板塊相對強弱（20 日動能與背離）",
        "| 比率 | 最新比值 | 20日變化 | 20MA 乖離 | 狀態 |",
        "| :--- | :--- | :--- | :--- | :--- |",
        *rows,
    ]
    return "\n".join(lines) + "\n", alerts


def draw_mode_panel(ax, df_sub, levels: dict, nearest_mode: dict, title: str, mode: str):
    closes = df_sub["Close"].squeeze()
    ax.plot(df_sub.index, closes, color="#0f172a", linewidth=1.8)

    if mode == "retrace":
        level_map, color_map, linestyle = levels["retrace"], RETRACE_COLORS, "--"
        fmt_label = lambda r: f"Ret {r*100:.1f}%"
    else:
        level_map, color_map, linestyle = levels["ext"], EXT_COLORS, ":"
        fmt_label = lambda r: f"Ext {r:.3f}"

    for r, lvl in level_map.items():
        color = color_map.get(r, "#64748b")
        ax.axhline(lvl, color=color, linestyle=linestyle, linewidth=1.1, alpha=0.88)
        ax.text(
            df_sub.index[-1],
            lvl,
            f" {fmt_label(r)} ({lvl:,.0f})",
            color=color,
            fontsize=8,
            va="center",
            ha="left",
        )

    ax.axhline(nearest_mode["level"], color="#dc2626", linestyle="-", linewidth=1.5, alpha=0.55)
    ax.set_title(
        f"{title} | Nearest: {nearest_mode['label']} ({nearest_mode['diff_pct']:+.2f}%)",
        fontsize=10,
        fontweight="bold",
    )
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.tick_params(axis="x", labelsize=8, rotation=20)
    ax.tick_params(axis="y", labelsize=8)

    y_min = min(float(closes.min()), levels["low"], min(level_map.values()))
    y_max = max(float(closes.max()), levels["high"], max(level_map.values()))
    pad = (y_max - y_min) * 0.08 if y_max > y_min else 1.0
    ax.set_ylim(y_min - pad, y_max + pad)


def save_separated_charts(item: dict, df_1y: pd.DataFrame, window_data: dict, charts_dir: str) -> dict:
    safe_sym = sanitize_filename(item["symbol"])
    close = get_scalar(df_1y["Close"].iloc[-1])
    saved = {}
    for mode, mode_title, filename in [
        ("retrace", "Retracement", f"{safe_sym}_retrace.png"),
        ("ext", "Extension", f"{safe_sym}_ext.png"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharex=False)
        fig.subplots_adjust(right=0.88, wspace=0.28)
        for ax, (label, trading_days) in zip(axes, WINDOWS):
            sub_df = df_1y.tail(trading_days) if trading_days else df_1y
            nearest_mode = find_nearest_level(close, window_data[label], mode=mode)
            draw_mode_panel(
                ax, sub_df, window_data[label], nearest_mode, f"{item['symbol']} ({label})", mode
            )
        axes[1].margins(x=0.05)
        fig.suptitle(f"{item['symbol']} 3M / 1Y Fibonacci {mode_title}", fontsize=13, fontweight="bold")
        out_png = os.path.join(charts_dir, filename)
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved[mode] = filename
    return saved


def format_ma_bias_line(ma_info: dict, rsi: float | None) -> str:
    parts = []
    for w in (20, 60, 200):
        ma, bias = ma_info[w]
        if ma is not None:
            parts.append(f"{w}MA `{ma:,.2f}` (`{bias:+.2f}%`)")
        else:
            parts.append(f"{w}MA N/A")
    rsi_str = f"RSI(14) `{rsi:.1f}`" if rsi is not None else "RSI(14) N/A"
    return " / ".join(parts) + f"｜{rsi_str}"


def analyze_index(
    item: dict,
    today: str,
    charts_dir: str,
    cache_dir: str | None = None,
    force_refresh: bool = False,
) -> tuple[str, list[str], dict, float | None, pd.Series | None]:
    df = fetch_history(item["symbol"], cache_dir=cache_dir, force_refresh=force_refresh)
    if df.empty:
        print(f"[WARN] Failed to fetch data for {item['symbol']}")
        msg = f"### [{item['name']}]({item['url']}) (`{item['symbol']}`)\n- 無法取得資料\n"
        empty_conf = {
            "summary_row": f"| {item['name']} | N/A | 資料不足 | — | — | — |",
            "markdown": None,
        }
        return msg, [], empty_conf, None, None

    closes = df["Close"].squeeze().dropna()
    close = float(closes.iloc[-1])
    last_date = pd.Timestamp(closes.index[-1]).strftime("%Y-%m-%d")

    df_1y = df.tail(252)
    window_data = {
        label: calc_window_levels(df_1y.tail(days) if days else df_1y)
        for label, days in WINDOWS
    }
    w3, w1 = window_data["3M"], window_data["1Y"]
    n3, n1 = find_nearest_level(close, w3, "all"), find_nearest_level(close, w1, "all")

    ma_info = calc_ma_bias(closes, close)
    rsi = calc_rsi(closes, period=14)

    alerts = find_alerts(item["name"], close, w3, w1)
    confluence_info = analyze_confluence_sandwich(
        item["name"], close, w3, w1, ma_info=ma_info, top_n=CONFLUENCE_TOP_N
    )

    saved_charts = save_separated_charts(item, df_1y, window_data, charts_dir)
    retrace_img = f"charts/{today}/{saved_charts['retrace']}"
    ext_img = f"charts/{today}/{saved_charts['ext']}"

    lines = [
        f"### [{item['name']}]({item['url']}) (`{item['symbol']}`)",
        f"- **最新收盤**：`{close:,.2f}`（資料日 `{last_date}`）｜**均線乖離與動能**：{format_ma_bias_line(ma_info, rsi)}",
        f"- **3M 波段**：高 `{w3['high']:,.2f}` / 低 `{w3['low']:,.2f}`｜最近位：**{n3['kind']} {n3['label']}**（`{n3['level']:,.2f}`，{n3['direction']} `{abs(n3['diff_pct']):.2f}%`）",
        f"- **1Y 波段**：高 `{w1['high']:,.2f}` / 低 `{w1['low']:,.2f}`｜最近位：**{n1['kind']} {n1['label']}**（`{n1['level']:,.2f}`，{n1['direction']} `{abs(n1['diff_pct']):.2f}%`）",
        "",
        f"![{item['name']} 回撤支撐圖]({retrace_img})",
        "",
        f"![{item['name']} 擴張目標圖]({ext_img})",
        "",
        "| 類型 | 比例 | 3M 點位 | 1Y 點位 | 備註 |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in RETRACE_RATIOS:
        lbl = f"{r*100:.1f}%"
        tags = []
        if n3["kind"] == "回撤" and n3["label"] == lbl:
            tags.append(f"3M最近 {n3['diff_pct']:+.2f}%")
        if n1["kind"] == "回撤" and n1["label"] == lbl:
            tags.append(f"1Y最近 {n1['diff_pct']:+.2f}%")
        lines.append(
            f"| 回撤支撐 | {lbl} | `{w3['retrace'][r]:,.2f}` | `{w1['retrace'][r]:,.2f}` | {' / '.join(tags)} |"
        )
    for r in EXT_RATIOS:
        lbl = f"{r:.3f}"
        tags = []
        if n3["kind"] == "擴張" and n3["label"] == lbl:
            tags.append(f"3M最近 {n3['diff_pct']:+.2f}%")
        if n1["kind"] == "擴張" and n1["label"] == lbl:
            tags.append(f"1Y最近 {n1['diff_pct']:+.2f}%")
        lines.append(
            f"| 擴張目標 | {lbl} | `{w3['ext'][r]:,.2f}` | `{w1['ext'][r]:,.2f}` | {' / '.join(tags)} |"
        )

    print(f"[OK] {item['symbol']} date={last_date} close={close:,.2f}, rows={len(df)}")
    return "\n".join(lines) + "\n", alerts, confluence_info, close, closes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--force-refresh", action="store_true")
    args, _ = parser.parse_known_args()

    today = dt.date.today().isoformat()
    charts_dir = os.path.join("reports", "charts", today)
    os.makedirs(charts_dir, exist_ok=True)

    all_alerts = []
    summary_rows = []
    confluence_blocks = []
    body_sections = []
    sp500_close = None
    valid_count = 0
    closes_map: dict[str, pd.Series] = {}

    for item in INDICES:
        sec, alerts, conf_info, close_val, closes_s = analyze_index(
            item,
            today=today,
            charts_dir=charts_dir,
            cache_dir=args.cache_dir,
            force_refresh=args.force_refresh,
        )
        body_sections.append(sec)
        all_alerts.extend(alerts)
        summary_rows.append(conf_info["summary_row"])
        if conf_info["markdown"]:
            confluence_blocks.append(conf_info["markdown"])
        if close_val is not None:
            valid_count += 1
            if closes_s is not None:
                closes_map[item["symbol"]] = closes_s
            if item["symbol"] == "^GSPC":
                sp500_close = close_val

    macro_md, macro_alerts = build_macro_and_vix_section(sp500_close=sp500_close)
    rel_md, rel_alerts = build_relative_strength_section(closes_map)
    all_alerts.extend(macro_alerts)
    all_alerts.extend(rel_alerts)

    header = [
        f"# 全球四大指數費波那契日報（{today}）\n",
        f"## 今日重點警示（距離關鍵位 ±{ALERT_THRESHOLD_PCT:.1f}%）",
    ]
    if all_alerts:
        header.extend(all_alerts)
    else:
        header.append("- 今日無指數落在關鍵位 ±0.8% 警示區內")

    header.extend([
        "",
        f"## 共振區夾層總覽（3M × 1Y 價差 <= {CONFLUENCE_THRESHOLD_PCT:.1f}%，分級 T1–T4 含備援）",
        "| 指數 | 現價 | 定位狀態 | 下緣地板 | 上緣天花板 | 夾層寬度 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
        *summary_rows,
        "",
    ])

    if confluence_blocks:
        header.extend(confluence_blocks)
    else:
        header.append("- 今日無明顯短長線共振區")

    header.append("\n---\n")
    report_md = (
        "\n".join(header)
        + macro_md
        + ("\n" + rel_md if rel_md else "")
        + "\n---\n\n"
        + "\n".join(body_sections)
    )

    out_path = os.path.join("reports", f"{today}.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    if valid_count >= MIN_VALID_INDICES:
        readme_md = report_md.replace("](charts/", "](reports/charts/")
        with open("README.md", "w", encoding="utf-8") as f:
            f.write(readme_md)
        print(f"Saved {out_path} and updated README.md (valid={valid_count})")
    else:
        print(f"[SKIP] Saved {out_path}, but skipped README.md update (valid={valid_count} < {MIN_VALID_INDICES})")


if __name__ == "__main__":
    main()