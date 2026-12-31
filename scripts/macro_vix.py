import math
import pandas as pd
import yfinance as yf

MACRO_TICKERS = [
    {"name": "10Y 美債殖利率", "symbol": "^TNX", "unit": "%", "kind": "yield"},
    {"name": "美元指數", "symbol": "DX-Y.NYB", "unit": "", "kind": "index"},
    {"name": "VIX 恐慌指數", "symbol": "^VIX", "unit": "", "kind": "vix"},
    {"name": "USD/TWD 匯率", "symbol": "TWD=X", "unit": "", "kind": "fx"},
]


def _normalize_macro_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    col = "Close" if "Close" in df.columns else df.columns[0]
    return df[[col]].rename(columns={col: "Close"}).dropna()


def build_macro_and_vix_section(sp500_close: float | None = None) -> tuple[str, list[str]]:
    """
    產出「宏觀溫度計」Markdown 區塊與「VIX 預期波動區間」摘要，
    並回傳可併入頂部警示的 alerts 清單。
    """
    rows = []
    alerts = []
    vix_latest = None

    for item in MACRO_TICKERS:
        sym = item["symbol"]
        df = yf.download(
            sym,
            period="6mo",
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        df = _normalize_macro_df(df)
        if df.empty or len(df) < 6:
            rows.append(f"| {item['name']} (`{sym}`) | N/A | N/A | N/A | 資料不足 |")
            continue

        closes = df["Close"]
        latest = float(closes.iloc[-1])
        prev_5d = float(closes.iloc[-6])
        chg_5d = latest - prev_5d
        chg_5d_pct = (chg_5d / prev_5d * 100) if prev_5d else 0.0

        ma20 = float(closes.rolling(20).mean().iloc[-1]) if len(closes) >= 20 else None
        bias20 = ((latest - ma20) / ma20 * 100) if ma20 else None

        if sym == "^VIX":
            vix_latest = latest

        # 簡單狀態判讀
        status = "中性"
        if sym == "^VIX":
            if latest >= 25:
                status = "⚠️ 高恐慌"
                alerts.append(f"- **宏觀警示**｜VIX 達 `{latest:.2f}`（≥ 25），波動風險偏高")
            elif latest >= 20:
                status = "留意升溫"
                alerts.append(f"- **宏觀提醒**｜VIX 達 `{latest:.2f}`（≥ 20），留意短線震盪")
        elif sym == "^TNX" and chg_5d >= 0.20:
            status = "⚠️ 殖利率急升"
            alerts.append(f"- **宏觀警示**｜10Y 美債殖利率 5 日 `{chg_5d:+.2f}%`，估值壓力上升")
        elif sym == "TWD=X" and bias20 is not None and bias20 >= 1.5:
            status = "⚠️ 台幣偏弱"
        elif bias20 is not None:
            status = "高於 20MA" if bias20 >= 0 else "低於 20MA"

        unit = item["unit"]
        chg_str = f"{chg_5d:+.2f}{unit} ({chg_5d_pct:+.2f}%)" if unit == "%" else f"{chg_5d_pct:+.2f}%"
        bias_str = f"{bias20:+.2f}%" if bias20 is not None else "N/A"
        rows.append(
            f"| {item['name']} (`{sym}`) | `{latest:,.2f}{unit}` | `{chg_str}` | `{bias_str}` | {status} |"
        )

    lines = [
        "## 宏觀溫度計",
        "| 指標 | 最新值 | 5日變化 | 20MA 乖離 | 狀態 |",
        "| :--- | :--- | :--- | :--- | :--- |",
        *rows,
    ]

    # VIX 反推 ^GSPC 1 個標準差預期波動區間
    if vix_latest is not None and sp500_close:
        horizons = [
            ("單日 (1D)", math.sqrt(252)),
            ("單週 (1W)", math.sqrt(52)),
            ("單月 (1M)", math.sqrt(12)),
        ]
        lines.extend([
            "",
            f"## VIX 隱含波動區間（以 S&P 500 `{sp500_close:,.2f}`、VIX `{vix_latest:.2f}` 估算）",
            "| 週期 | 預期幅度 (±1σ) | 下緣支撐 | 上緣壓力 |",
            "| :--- | :--- | :--- | :--- |",
        ])
        for label, denom in horizons:
            move_pct = (vix_latest / 100.0) / denom
            low_bound = sp500_close * (1.0 - move_pct)
            high_bound = sp500_close * (1.0 + move_pct)
            lines.append(
                f"| {label} | `±{move_pct * 100:.2f}%` | `{low_bound:,.2f}` | `{high_bound:,.2f}` |"
            )

    return "\n".join(lines) + "\n", alerts