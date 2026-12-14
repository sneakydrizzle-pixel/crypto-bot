from __future__ import annotations

import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


# ==============================================================================
# 1. CONFIGURATION (90-Day Proven 15m Pullback + Partial TP Settings)
# ==============================================================================
@dataclass
class StrategyConfig:
    ema_fast: int = 20
    ema_slow: int = 50
    adx_period: int = 14
    adx_min_trend: float = 20.0

    rsi_period: int = 14
    rsi_long_min: float = 35.0
    rsi_long_max: float = 58.0
    rsi_short_min: float = 42.0
    rsi_short_max: float = 65.0
    volume_ma_period: int = 20
    volume_spike_mult: float = 1.0

    atr_period: int = 14
    sl_atr_mult: float = 2.5
    tp1_rr: float = 1.2
    tp2_rr: float = 2.5


PAIRS = ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "LINK-USD", "AVAX-USD"]
USER_AGENT = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"


# ==============================================================================
# 2. INDICATORS
# ==============================================================================
def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, prev_close = df["high"], df["low"], df["close"].shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low = df["high"], df["low"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr_atr = atr(df, period=period).replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / tr_atr
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / tr_atr
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean().fillna(0.0)


def resample_ohlcv(df_5m: pd.DataFrame, rule: str) -> pd.DataFrame:
    tmp = df_5m.set_index("timestamp")
    return (
        tmp.resample(rule)
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
        .reset_index()
    )


# ==============================================================================
# 3. LIVE COINBASE FEED
# ==============================================================================
def _fetch_coinbase_chunk(args: tuple[str, int, int]) -> list[list[float]]:
    pid, start_ts, end_ts = args
    url = f"https://api.exchange.coinbase.com/products/{pid}/candles?granularity=300&start={start_ts}&end={end_ts}"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=15) as resp:
                batch = json.loads(resp.read().decode("utf-8"))
            if isinstance(batch, list):
                return [[int(c[0]) * 1000, float(c[3]), float(c[2]), float(c[1]), float(c[4]), float(c[5])] for c in batch]
            return []
        except Exception:
            time.sleep(0.3 * (attempt + 1))
    return []


def fetch_real_coinbase_5m(product_id: str, days: int = 12) -> pd.DataFrame:
    end_ts = int(time.time())
    start_ts = end_ts - days * 86400
    step = 300 * 300
    tasks = []
    cur = start_ts
    while cur < end_ts:
        nxt = min(cur + step, end_ts)
        tasks.append((product_id, cur, nxt))
        cur = nxt

    rows: list[list[float]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for chunk in pool.map(_fetch_coinbase_chunk, tasks):
            rows.extend(chunk)

    if not rows:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df


# ==============================================================================
# 4. NTFY PUSH NOTIFICATIONS (iPhone / Android / Desktop)
# ==============================================================================
def send_ntfy_alert(
    title: str,
    message: str,
    topic: str,
    priority: str = "high",
    tags: str = "bell",
) -> None:
    if not topic:
        return
    url = f"https://ntfy.sh/{topic}"
    req = urllib.request.Request(
        url,
        data=message.encode("utf-8"),
        headers={
            "User-Agent": USER_AGENT,
            "Title": title,
            "Priority": priority,
            "Tags": tags,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status >= 300:
                print(f"ntfy warning: HTTP {resp.status}")
    except Exception as exc:
        print(f"ntfy error: {exc}")


def fmt_px(price: float) -> str:
    return f"${price:,.4f}" if price < 10 else f"${price:,.2f}"


# ==============================================================================
# 5. LIVE SIGNAL SCANNER
# ==============================================================================
def scan_live_signals(
    pairs: Optional[list[str]] = None,
    ntfy_topic: str = "",
    send_test_alert: bool = False,
) -> None:
    if pairs is None:
        pairs = PAIRS
    sc = StrategyConfig()

    now_utc = pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M")
    print(f"=== LIVE MARKET SCAN (UTC: {now_utc}) ===")

    triggered_signals: list[str] = []
    summary_lines: list[str] = []

    for pid in pairs:
        df_5m = fetch_real_coinbase_5m(pid, days=12)
        if len(df_5m) < 2500:
            line = f"{pid:<9} | Insufficient data"
            print(line)
            summary_lines.append(line)
            continue

        d15 = resample_ohlcv(df_5m, "15min")
        d1h = resample_ohlcv(df_5m, "1h")
        d4h = resample_ohlcv(df_5m, "4h")

        d15["ema20"] = ema(d15["close"], 20)
        d15["rsi"] = rsi(d15["close"], sc.rsi_period)
        d15["atr"] = atr(d15, sc.atr_period)
        d15["vol_ma"] = d15["volume"].rolling(sc.volume_ma_period, min_periods=5).mean()
        d15["vol_ratio"] = d15["volume"] / d15["vol_ma"].replace(0.0, np.nan)

        d1h["ef"] = ema(d1h["close"], sc.ema_fast)
        d1h["es"] = ema(d1h["close"], sc.ema_slow)
        d1h["adx"] = adx(d1h, sc.adx_period)
        d4h["ef"] = ema(d4h["close"], sc.ema_fast)
        d4h["es"] = ema(d4h["close"], sc.ema_slow)

        c4, c1 = d4h.iloc[-1], d1h.iloc[-1]
        cur, prev = d15.iloc[-1], d15.iloc[-2]
        px = float(df_5m["close"].iloc[-1])

        if pd.isna(c1["adx"]) or c1["adx"] < sc.adx_min_trend:
            line = f"{pid:<9} | {fmt_px(px):>10} | WAIT (Low trend strength: 1H ADX {c1['adx']:.1f} < {sc.adx_min_trend:.0f})"
            print(line)
            summary_lines.append(f"{pid}: WAIT ({fmt_px(px)}, ADX {c1['adx']:.1f})")
            continue

        bull = c4["ef"] > c4["es"] and c4["close"] > c4["es"] and c1["ef"] > c1["es"] and c1["close"] > c1["ef"]
        bear = c4["ef"] < c4["es"] and c4["close"] < c4["es"] and c1["ef"] < c1["es"] and c1["close"] < c1["ef"]
        if not (bull or bear):
            line = f"{pid:<9} | {fmt_px(px):>10} | WAIT (4H & 1H EMAs not aligned, 1H ADX {c1['adx']:.1f})"
            print(line)
            summary_lines.append(f"{pid}: WAIT ({fmt_px(px)}, EMAs unaligned)")
            continue

        vol_ok = max(cur["vol_ratio"], prev["vol_ratio"]) >= sc.volume_spike_mult
        if bull:
            pullback = prev["low"] <= prev["ema20"] * 1.002 or cur["low"] <= cur["ema20"] * 1.002
            resume = cur["close"] > cur["open"] and cur["close"] > cur["ema20"] and sc.rsi_long_min <= cur["rsi"] <= sc.rsi_long_max
            if pullback and resume and vol_ok:
                sd = float(cur["atr"]) * sc.sl_atr_mult
                msg = (
                    f"BUY {pid} @ {fmt_px(px)}\n"
                    f"Stop Loss: {fmt_px(px - sd)}\n"
                    f"TP1 (50% + move SL to entry): {fmt_px(px + sd * sc.tp1_rr)}\n"
                    f"TP2 (final target): {fmt_px(px + sd * sc.tp2_rr)}"
                )
                print(f"{pid:<9} | >>> BUY SIGNAL @ {fmt_px(px)} <<<")
                triggered_signals.append(msg)
                send_ntfy_alert(
                    title=f"BUY Signal: {pid}",
                    message=msg,
                    topic=ntfy_topic,
                    priority="urgent",
                    tags="chart_with_upwards_trend,moneybag",
                )
            else:
                line = f"{pid:<9} | {fmt_px(px):>10} | WAIT (BULL trend, waiting for 15m EMA20 pullback | RSI {cur['rsi']:.1f})"
                print(line)
                summary_lines.append(f"{pid}: WAIT BULL ({fmt_px(px)}, RSI {cur['rsi']:.1f})")
        else:
            pullback = prev["high"] >= prev["ema20"] * 0.998 or cur["high"] >= cur["ema20"] * 0.998
            resume = cur["close"] < cur["open"] and cur["close"] < cur["ema20"] and sc.rsi_short_min <= cur["rsi"] <= sc.rsi_short_max
            if pullback and resume and vol_ok:
                sd = float(cur["atr"]) * sc.sl_atr_mult
                msg = (
                    f"SELL {pid} @ {fmt_px(px)}\n"
                    f"Stop Loss: {fmt_px(px + sd)}\n"
                    f"TP1 (50% + move SL to entry): {fmt_px(px - sd * sc.tp1_rr)}\n"
                    f"TP2 (final target): {fmt_px(px - sd * sc.tp2_rr)}"
                )
                print(f"{pid:<9} | >>> SELL SIGNAL @ {fmt_px(px)} <<<")
                triggered_signals.append(msg)
                send_ntfy_alert(
                    title=f"SELL Signal: {pid}",
                    message=msg,
                    topic=ntfy_topic,
                    priority="urgent",
                    tags="chart_with_downwards_trend,moneybag",
                )
            else:
                line = f"{pid:<9} | {fmt_px(px):>10} | WAIT (BEAR trend, waiting for 15m EMA20 bounce | RSI {cur['rsi']:.1f})"
                print(line)
                summary_lines.append(f"{pid}: WAIT BEAR ({fmt_px(px)}, RSI {cur['rsi']:.1f})")

    if send_test_alert and not triggered_signals:
        send_ntfy_alert(
            title="Crypto Bot Test Scan OK",
            message="No BUY/SELL signals right now. Current market:\n" + "\n".join(summary_lines),
            topic=ntfy_topic,
            priority="default",
            tags="white_check_mark",
        )


if __name__ == "__main__":
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    test_flag = os.environ.get("SEND_TEST_ALERT", "false").strip().lower() == "true"
    scan_live_signals(ntfy_topic=topic, send_test_alert=test_flag)