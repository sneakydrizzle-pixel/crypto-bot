from __future__ import annotations

import json
import os
import time
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


# ==============================================================================
# 1. USER SETTINGS & STRATEGY CONFIG (BotV3: Trend Mode [ESY Hours + <=6% 24h Cap] + Fade Reversal Mode)
# ==============================================================================
ACCOUNT_BALANCE = float(os.environ.get("ACCOUNT_BALANCE", "").strip() or "1000")
RISK_PER_TRADE_PCT = float(os.environ.get("RISK_PCT", "").strip() or "0.007")
BTCC_LEVERAGE = int(os.environ.get("BTCC_LEVERAGE", "").strip() or "5")
MORNING_SUMMARY_HOUR_PT = 8  # Daily summary at 8:00 AM PT
USE_ESY_HOURS = os.environ.get("USE_ESY_HOURS", "true").strip().lower() != "false"
ACTIVE_HOURS_PT = ((8, 13), (16, 23))  # 8:00 AM–1:00 PM & 4:00 PM–11:00 PM PT


def is_esy_active_hours(now_pt: datetime) -> bool:
    if not USE_ESY_HOURS:
        return True
    h = now_pt.hour
    return any(start <= h < end for start, end in ACTIVE_HOURS_PT)

# Optional: Add any extra manual trade you are holding to get live HOLD / EXIT alerts
# (Every BUY/SELL signal the bot sends is ALSO auto-tracked until TP2, SL, or trend flip!)
def _parse_open_positions_env() -> list[dict]:
    raw = os.environ.get("OPEN_POSITIONS", "").strip()
    out: list[dict] = []
    for item in raw.split(","):
        parts = [x.strip() for x in item.split(":")]
        if len(parts) == 3:
            try:
                out.append({"pair": parts[0].upper(), "side": parts[1].upper(), "entry": float(parts[2])})
            except ValueError:
                pass
    return out

OPEN_POSITIONS: list[dict] = _parse_open_positions_env()

STATE_FILE = Path(".bot_state.json")
_DEFAULT_PAIRS = "BTC-USD,ETH-USD,SOL-USD,XRP-USD,LINK-USD,AVAX-USD,DOGE-USD,SUI-USD,ADA-USD,PEPE-USD,TIA-USD,STX-USD,APT-USD,HBAR-USD,NEAR-USD,LTC-USD,EVAA-USDT,KAS-USDT,FARTCOIN-USDT,DOGS-USDT,BRETT-USDT,BNB-USDT,TRX-USDT,FIL-USD,LDO-USD,CRV-USD"
PAIRS = [p.strip().upper() for p in (os.environ.get("PAIRS", "").strip() or _DEFAULT_PAIRS).split(",") if p.strip() and p.strip().upper() not in {"OP-USD", "OP-USDT", "ATOM-USD", "ATOM-USDT", "BLESS-USD", "BLESS-USDT", "SEI-USD", "SEI-USDT", "ONDO-USD", "ONDO-USDT", "FIGHT-USD", "FIGHT-USDT"}]
USER_AGENT = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"


@dataclass
class StrategyConfig:
    ema_fast: int = 20
    ema_slow: int = 50
    adx_period: int = 14
    adx1_min_trend: float = 14.0
    adx4_min_trend: float = 12.0

    rsi_period: int = 14
    rsi_long_min: float = 32.0
    rsi_long_max: float = 60.0
    rsi_short_min: float = 40.0
    rsi_short_max: float = 68.0
    pullback_tol: float = 0.003
    volume_ma_period: int = 20
    volume_spike_mult: float = 1.2

    atr_period: int = 14
    sl_atr_mult: float = 3.8
    tp1_rr: float = 0.45
    tp2_rr: float = 2.0
    trail_atr_mult: float = 1.5
    max_ext_24h_pct: float = 6.0      # BotV3 Trend cap: skip chased >6% 24h moves
    fade_min_ext_pct: float = 6.0     # BotV3 Fade trigger: >=6% 24h extension
    fade_rsi_1h_short: float = 65.0   # BotV3 Fade-Short: 1H RSI >= 65 (with BTC 4H Bear)
    fade_rsi_1h_long: float = 35.0    # BotV3 Fade-Long:  1H RSI <= 35 (with BTC 4H Bull)


# ==============================================================================
# 2. INDICATORS & STATE HELPERS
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


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("alerts", {})
                data.setdefault("last_morning_date", "")
                data.setdefault("auto_positions", {})
                data.setdefault("stats", {"tp1_wins": 0, "tp2_hits": 0, "trail_be_exits": 0, "full_sl_losses": 0, "by_coin": {}})
                data.setdefault("fade_stats", {"tp1_wins": 0, "tp2_hits": 0, "trail_be_exits": 0, "full_sl_losses": 0, "by_coin": {}})
                return data
        except Exception:
            pass
    return {"alerts": {}, "last_morning_date": "", "auto_positions": {}, "stats": {"tp1_wins": 0, "tp2_hits": 0, "trail_be_exits": 0, "full_sl_losses": 0, "by_coin": {}}, "fade_stats": {"tp1_wins": 0, "tp2_hits": 0, "trail_be_exits": 0, "full_sl_losses": 0, "by_coin": {}}}


def save_state(state: dict) -> None:
    try:
        STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    except Exception:
        pass




def _record_stat(stats: dict, pid: str, event: str) -> None:
    by_coin = stats.setdefault("by_coin", {})
    c = by_coin.setdefault(pid, {"w": 0, "l": 0, "tp2": 0})
    if event == "TP1":
        stats["tp1_wins"] = stats.get("tp1_wins", 0) + 1
        c["w"] += 1
    elif event == "TP2":
        stats["tp2_hits"] = stats.get("tp2_hits", 0) + 1
        c["tp2"] += 1
    elif event == "TRAIL_BE":
        stats["trail_be_exits"] = stats.get("trail_be_exits", 0) + 1
    elif event == "SL":
        stats["full_sl_losses"] = stats.get("full_sl_losses", 0) + 1
        c["l"] += 1


def format_scoreboard(stats: dict) -> str:
    w = int(stats.get("tp1_wins", 0))
    l = int(stats.get("full_sl_losses", 0))
    tp2 = int(stats.get("tp2_hits", 0))
    tbe = int(stats.get("trail_be_exits", 0))
    total = w + l
    if total == 0:
        return "Bot V0 Scoreboard: 0W - 0L (tracking started)"
    wr = (w / total) * 100.0
    line = f"Bot V0 Scoreboard: {w}W - {l}L ({wr:.1f}% WR) | TP2: {tp2} | Trail/BE: {tbe}"
    by_coin = stats.get("by_coin", {})
    ranked_win = sorted(
        [(k, v) for k, v in by_coin.items() if v.get("w", 0) > 0],
        key=lambda kv: (kv[1].get("w", 0) - kv[1].get("l", 0), kv[1].get("w", 0)),
        reverse=True,
    )
    top = [f"{k.split('-')[0]} {v['w']}W-{v['l']}L" for k, v in ranked_win[:3]]
    if top:
        line += "\nTop Coins: " + ", ".join(top)
    ranked_loss = sorted(
        [(k, v) for k, v in by_coin.items() if v.get("l", 0) > 0],
        key=lambda kv: (kv[1].get("l", 0), kv[1].get("l", 0) - kv[1].get("w", 0)),
        reverse=True,
    )
    losses = [f"{k.split('-')[0]} {v['w']}W-{v['l']}L" for k, v in ranked_loss[:5]]
    if losses:
        line += "\nLoss Coins: " + ", ".join(losses)
    return line


def format_fade_scoreboard(fade_stats: dict) -> str:
    w = int(fade_stats.get("tp1_wins", 0))
    l = int(fade_stats.get("full_sl_losses", 0))
    tp2 = int(fade_stats.get("tp2_hits", 0))
    total = w + l
    if total == 0:
        return "BotV3 Fade Scoreboard: 0W - 0L (watching)"
    wr = (w / total) * 100.0
    return f"BotV3 Fade Scoreboard: {w}W - {l}L ({wr:.1f}% WR) | TP2: {tp2}"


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


def _fetch_gate_chunk(args: tuple[str, int, int]) -> list[list[float]]:
    contract, start_ts, end_ts = args
    url = f"https://api.gateio.ws/api/v4/futures/usdt/candlesticks?contract={contract}&interval=5m&from={start_ts}&to={end_ts}"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=15) as resp:
                batch = json.loads(resp.read().decode("utf-8"))
            if isinstance(batch, list):
                return [[int(c["t"]) * 1000, float(c["o"]), float(c["h"]), float(c["l"]), float(c["c"]), float(c["v"])] for c in batch]
            return []
        except Exception:
            time.sleep(0.3 * (attempt + 1))
    return []


def fetch_gate_futures_5m(product_id: str, days: int = 12) -> pd.DataFrame:
    base = product_id.split("-")[0].upper()
    contract = f"{base}_USDT"
    end_ts = int(time.time())
    start_ts = end_ts - days * 86400
    step = 400 * 300
    tasks = []
    cur = start_ts
    while cur < end_ts:
        nxt = min(cur + step, end_ts)
        tasks.append((contract, cur, nxt))
        cur = nxt

    rows: list[list[float]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for chunk in pool.map(_fetch_gate_chunk, tasks):
            rows.extend(chunk)

    if not rows:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df


def fetch_candles_5m(product_id: str, days: int = 12) -> pd.DataFrame:
    if product_id.endswith("-USD"):
        df = fetch_real_coinbase_5m(product_id, days=days)
        if len(df) >= 2500:
            return df
    return fetch_gate_futures_5m(product_id, days=days)


# ==============================================================================
# 4. NTFY PUSH NOTIFICATIONS & BTCC POSITION SIZING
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
            "Title": title.encode("latin-1", "ignore").decode("latin-1").strip() or "Crypto Bot V0",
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


def fetch_fear_and_greed() -> str:
    try:
        req = urllib.request.Request(
            "https://api.alternative.me/fng/?limit=1",
            headers={"User-Agent": USER_AGENT},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            d = json.loads(resp.read().decode("utf-8"))["data"][0]
            return f"{d['value']} ({d['value_classification']})"
    except Exception:
        return ""


def fetch_crypto_news(limit: int = 3) -> list[str]:
    for url in ("https://cointelegraph.com/rss", "https://decrypt.co/feed"):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=5) as resp:
                root = ET.fromstring(resp.read())
            titles = []
            for item in root.findall(".//item")[:limit]:
                t = (item.findtext("title") or "").strip()
                if t:
                    titles.append(t)
            if titles:
                return titles
        except Exception:
            continue
    return []


def fmt_raw(price: float) -> str:
    if price < 0.01:
        return f"{price:.8f}".rstrip("0").rstrip(".")
    if price < 10:
        return f"{price:.4f}".rstrip("0").rstrip(".")
    return f"{price:.2f}"


def fmt_px(price: float) -> str:
    if price < 0.01:
        return f"${price:,.8f}"
    if price < 10:
        return f"${price:,.4f}"
    return f"${price:,.2f}"


def _fmt_eta_dur(hrs: float) -> str:
    if hrs < 1.0:
        mins = max(15, int(round((hrs * 60.0) / 5.0) * 5))
        return f"{mins}m"
    if hrs < 36.0:
        return f"{hrs:.1f}h" if hrs < 10.0 else f"{int(round(hrs))}h"
    return f"{hrs / 24.0:.1f}d"


def estimate_tp_eta(
    d15: pd.DataFrame,
    side: str,
    sl_atr_mult: float,
    tp1_rr: float,
    tp2_rr: float,
    adx_1h: float,
) -> tuple[str, str]:
    closes = d15["close"].to_numpy()
    highs = d15["high"].to_numpy()
    lows = d15["low"].to_numpy()
    ema20 = d15["ema20"].to_numpy()
    atrs = d15["atr"].to_numpy()
    n = len(closes)
    t1_dir, t1_all, t2_all = [], [], []

    for i in range(50, max(50, n - 4)):
        a = atrs[i]
        if not np.isfinite(a) or a <= 0:
            continue
        is_bull = closes[i] > ema20[i]
        is_bear = closes[i] < ema20[i]
        if not (is_bull or is_bear):
            continue
        bar_side = "BUY" if is_bull else "SELL"
        entry = closes[i]
        sd = a * sl_atr_mult
        d1 = sd * tp1_rr
        d2 = sd * tp2_rr
        end = min(n, i + 288)
        if bar_side == "BUY":
            h_sl = np.where(lows[i + 1:end] <= entry - sd)[0]
            h1 = np.where(highs[i + 1:end] >= entry + d1)[0]
            h2 = np.where(highs[i + 1:end] >= entry + d2)[0]
        else:
            h_sl = np.where(highs[i + 1:end] >= entry + sd)[0]
            h1 = np.where(lows[i + 1:end] <= entry - d1)[0]
            h2 = np.where(lows[i + 1:end] <= entry - d2)[0]
        sl_idx = int(h_sl[0]) if len(h_sl) else 999999
        if len(h1) and int(h1[0]) < sl_idx:
            hrs = (int(h1[0]) + 1) * 0.25
            t1_all.append(hrs)
            if bar_side == side:
                t1_dir.append(hrs)
        if len(h2) and int(h2[0]) < sl_idx:
            hrs = (int(h2[0]) + 1) * 0.25
            t2_all.append(hrs)

    adx_factor = max(0.85, min(1.15, 24.0 / max(14.0, float(adx_1h))))

    def _window(dir_vals: list[float], all_vals: list[float], fb_lo: float, fb_hi: float, p_lo: float, p_hi: float):
        vals = dir_vals if len(dir_vals) >= 40 else all_vals
        if len(vals) >= 10:
            lo = float(np.percentile(vals, p_lo)) * adx_factor
            med = float(np.median(vals)) * adx_factor
            hi = float(np.percentile(vals, p_hi)) * adx_factor
        else:
            lo = fb_lo * adx_factor
            med = (fb_lo + fb_hi) / 3.0 * adx_factor
            hi = fb_hi * adx_factor
        lo = max(0.25, lo)
        hi = max(lo + 0.5, hi)
        return lo, med, hi

    lo1, m1, hi1 = _window(t1_dir, t1_all, 0.25, 6.0, 5, 92)
    lo2, m2, hi2 = _window([], t2_all, 1.5, 42.0, 3, 97)
    lo2 = max(0.5, lo2 * 0.65)
    hi2 = max(hi2 * 1.25, hi1 * 2.0)

    eta1 = f"{_fmt_eta_dur(lo1)} → ~{_fmt_eta_dur(m1)} → {_fmt_eta_dur(hi1)}"
    eta2 = f"{_fmt_eta_dur(lo2)} → ~{_fmt_eta_dur(m2)} → {_fmt_eta_dur(hi2)}"
    return eta1, eta2


def calc_btcc_size(px: float, stop_dist: float, balance: float, risk_pct: float, leverage: int) -> dict:
    risk_usd = balance * risk_pct
    qty = min(risk_usd / stop_dist, (balance * 0.40) / px)
    notional = qty * px
    margin = notional / max(1, leverage)
    return {"qty": qty, "notional": notional, "margin": margin, "risk_usd": risk_usd}


def check_open_position(pos: dict, df_5m: pd.DataFrame, d15: pd.DataFrame, d1h: pd.DataFrame, d4h: pd.DataFrame, sc: StrategyConfig) -> tuple[str, bool]:
    pair = pos["pair"]
    side = pos["side"].upper()
    entry = float(pos["entry"])
    px = float(df_5m["close"].iloc[-1])
    c4, c1, cur = d4h.iloc[-1], d1h.iloc[-1], d15.iloc[-1]
    trail_dist = float(cur["atr"]) * sc.trail_atr_mult
    pnl_pct = ((px - entry) / entry * 100.0) if side == "LONG" else ((entry - px) / entry * 100.0)

    bull_aligned = c4["ef"] > c4["es"] and c1["ef"] > c1["es"]
    bear_aligned = c4["ef"] < c4["es"] and c1["ef"] < c1["es"]

    if side == "LONG":
        if bear_aligned:
            return f"EXIT {pair} LONG @ {fmt_px(px)} ({pnl_pct:+.2f}%) — 4H/1H trend flipped BEARISH", True
        if c1["adx"] < 15 and cur["close"] < cur["ema20"]:
            return f"CAUTION {pair} LONG @ {fmt_px(px)} ({pnl_pct:+.2f}%) — Momentum fading below 15m EMA20", False
        trail_sl = px - trail_dist
        return f"HOLD {pair} LONG @ {fmt_px(px)} ({pnl_pct:+.2f}%) | Suggested Trail SL: {fmt_px(trail_sl)}", False
    else:
        if bull_aligned:
            return f"EXIT {pair} SHORT @ {fmt_px(px)} ({pnl_pct:+.2f}%) — 4H/1H trend flipped BULLISH", True
        if c1["adx"] < 15 and cur["close"] > cur["ema20"]:
            return f"CAUTION {pair} SHORT @ {fmt_px(px)} ({pnl_pct:+.2f}%) — Momentum fading above 15m EMA20", False
        trail_sl = px + trail_dist
        return f"HOLD {pair} SHORT @ {fmt_px(px)} ({pnl_pct:+.2f}%) | Suggested Trail SL: {fmt_px(trail_sl)}", False


def check_auto_position(
    pid: str,
    auto_pos: dict,
    px: float,
    atr_15m: float,
    trail_mult: float,
    d1h: pd.DataFrame,
    d4h: pd.DataFrame,
    now_ts: int,
    ntfy_topic: str,
    stats: Optional[dict] = None,
    label_prefix: str = "",
) -> Optional[str]:
    if now_ts - auto_pos.get("opened_ts", now_ts) > 7 * 86400:
        return "EXPIRED"

    side = auto_pos["side"].upper()
    entry = float(auto_pos["entry"])
    sl = float(auto_pos["sl"])
    tp1 = float(auto_pos["tp1"])
    tp2 = float(auto_pos["tp2"])
    c4, c1 = d4h.iloc[-1], d1h.iloc[-1]

    bull_aligned = c4["ef"] > c4["es"] and c1["ef"] > c1["es"]
    bear_aligned = c4["ef"] < c4["es"] and c1["ef"] < c1["es"]
    pnl_pct = ((px - entry) / entry * 100.0) if side == "LONG" else ((entry - px) / entry * 100.0)

    if side == "LONG":
        if px <= sl:
            if auto_pos.get("tp1_hit"):
                msg = f"EXIT {pid} LONG @ {fmt_px(px)} ({pnl_pct:+.2f}%) — Trail/Breakeven SL ({fmt_px(sl)}) hit after TP1."
                print(f"  [AUTO-TRAIL-EXIT] {msg}")
                if stats is not None: _record_stat(stats, pid, "TRAIL_BE")
                send_ntfy_alert(f"{label_prefix}EXIT (Trail/BE after TP1): {pid}", msg, ntfy_topic, priority="default", tags="white_check_mark")
            else:
                msg = f"EXIT {pid} LONG @ {fmt_px(px)} ({pnl_pct:+.2f}%) — Stop Loss ({fmt_px(sl)}) hit."
                print(f"  [AUTO-EXIT] {msg}")
                if stats is not None: _record_stat(stats, pid, "SL")
                send_ntfy_alert(f"{label_prefix}EXIT (SL Hit): {pid}", msg, ntfy_topic, priority="urgent", tags="octagonal_sign")
            return "CLOSED"
        if px >= tp2:
            msg = f"EXIT {pid} LONG @ {fmt_px(px)} ({pnl_pct:+.2f}%) — Final target TP2 ({fmt_px(tp2)}) hit!"
            print(f"  [AUTO-EXIT] {msg}")
            if stats is not None: _record_stat(stats, pid, "TP2")
            send_ntfy_alert(f"{label_prefix}EXIT (TP2 Hit): {pid}", msg, ntfy_topic, priority="urgent", tags="tada,moneybag")
            return "CLOSED"
        if bear_aligned:
            msg = f"EXIT {pid} LONG @ {fmt_px(px)} ({pnl_pct:+.2f}%) — 4H/1H trend flipped BEARISH."
            print(f"  [AUTO-EXIT] {msg}")
            send_ntfy_alert(f"{label_prefix}EXIT Alert: {pid}", msg, ntfy_topic, priority="urgent", tags="warning")
            return "CLOSED"
        if not auto_pos.get("tp1_hit") and px >= tp1:
            auto_pos["tp1_hit"] = True
            auto_pos["sl"] = max(entry, px - atr_15m * trail_mult)
            msg = f"TP1 HIT {pid} LONG @ {fmt_px(px)} ({pnl_pct:+.2f}%) — Take 50% profit & trail SL ({fmt_px(auto_pos['sl'])})."
            print(f"  [AUTO-TP1] {msg}")
            if stats is not None: _record_stat(stats, pid, "TP1")
            send_ntfy_alert(f"{label_prefix}TP1 Hit: {pid}", msg, ntfy_topic, priority="high", tags="white_check_mark")
        elif auto_pos.get("tp1_hit"):
            auto_pos["sl"] = max(sl, px - atr_15m * trail_mult)
    else:
        if px >= sl:
            if auto_pos.get("tp1_hit"):
                msg = f"EXIT {pid} SHORT @ {fmt_px(px)} ({pnl_pct:+.2f}%) — Trail/Breakeven SL ({fmt_px(sl)}) hit after TP1."
                print(f"  [AUTO-TRAIL-EXIT] {msg}")
                if stats is not None: _record_stat(stats, pid, "TRAIL_BE")
                send_ntfy_alert(f"{label_prefix}EXIT (Trail/BE after TP1): {pid}", msg, ntfy_topic, priority="default", tags="white_check_mark")
            else:
                msg = f"EXIT {pid} SHORT @ {fmt_px(px)} ({pnl_pct:+.2f}%) — Stop Loss ({fmt_px(sl)}) hit."
                print(f"  [AUTO-EXIT] {msg}")
                if stats is not None: _record_stat(stats, pid, "SL")
                send_ntfy_alert(f"{label_prefix}EXIT (SL Hit): {pid}", msg, ntfy_topic, priority="urgent", tags="octagonal_sign")
            return "CLOSED"
        if px <= tp2:
            msg = f"EXIT {pid} SHORT @ {fmt_px(px)} ({pnl_pct:+.2f}%) — Final target TP2 ({fmt_px(tp2)}) hit!"
            print(f"  [AUTO-EXIT] {msg}")
            if stats is not None: _record_stat(stats, pid, "TP2")
            send_ntfy_alert(f"{label_prefix}EXIT (TP2 Hit): {pid}", msg, ntfy_topic, priority="urgent", tags="tada,moneybag")
            return "CLOSED"
        if bull_aligned:
            msg = f"EXIT {pid} SHORT @ {fmt_px(px)} ({pnl_pct:+.2f}%) — 4H/1H trend flipped BULLISH."
            print(f"  [AUTO-EXIT] {msg}")
            send_ntfy_alert(f"{label_prefix}EXIT Alert: {pid}", msg, ntfy_topic, priority="urgent", tags="warning")
            return "CLOSED"
        if not auto_pos.get("tp1_hit") and px <= tp1:
            auto_pos["tp1_hit"] = True
            auto_pos["sl"] = min(entry, px + atr_15m * trail_mult)
            msg = f"TP1 HIT {pid} SHORT @ {fmt_px(px)} ({pnl_pct:+.2f}%) — Take 50% profit & trail SL ({fmt_px(auto_pos['sl'])})."
            print(f"  [AUTO-TP1] {msg}")
            if stats is not None: _record_stat(stats, pid, "TP1")
            send_ntfy_alert(f"{label_prefix}TP1 Hit: {pid}", msg, ntfy_topic, priority="high", tags="white_check_mark")
        elif auto_pos.get("tp1_hit"):
            auto_pos["sl"] = min(sl, px + atr_15m * trail_mult)

    return f"AUTO-TRACK {pid} {side} @ {fmt_px(px)} ({pnl_pct:+.2f}%)"


# ==============================================================================
# 5. LIVE SIGNAL SCANNER (V7 + Auto-Exit Tracking + BTCC Sizing + Morning Summary)
# ==============================================================================
def scan_live_signals(
    pairs: Optional[list[str]] = None,
    ntfy_topic: str = "",
    send_test_alert: bool = False,
    open_positions: Optional[list[dict]] = None,
    balance: float = ACCOUNT_BALANCE,
    risk_pct: float = RISK_PER_TRADE_PCT,
    leverage: int = BTCC_LEVERAGE,
) -> None:
    if pairs is None:
        pairs = PAIRS
    if open_positions is None:
        open_positions = OPEN_POSITIONS
    sc = StrategyConfig()
    state = load_state()
    auto_positions = state.setdefault("auto_positions", {})
    stats = state.setdefault("stats", {"tp1_wins": 0, "tp2_hits": 0, "trail_be_exits": 0, "full_sl_losses": 0, "by_coin": {}})
    fade_stats = state.setdefault("fade_stats", {"tp1_wins": 0, "tp2_hits": 0, "trail_be_exits": 0, "full_sl_losses": 0, "by_coin": {}})
    now_ts = int(time.time())

    now_pt = datetime.now(ZoneInfo("America/Los_Angeles"))
    today_pt = now_pt.strftime("%Y-%m-%d")
    is_morning_window = (now_pt.hour == MORNING_SUMMARY_HOUR_PT) and (state.get("last_morning_date") != today_pt)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    fg_text = fetch_fear_and_greed()
    news_list = fetch_crypto_news(limit=3)
    active_session = is_esy_active_hours(now_pt)
    sess_label = "ACTIVE (ESY Hours)" if active_session else "PAUSED (Outside ESY Hours: 8a-1p & 4p-11p PT)"
    # Fetch BTC-USD once to determine macro 4H trend for BotV3 Fade Mode
    btc_df_5m = fetch_candles_5m("BTC-USD", days=12)
    btc_4h_bull = False
    btc_4h_bear = False
    btc_4h_label = "NEUTRAL"
    if len(btc_df_5m) >= 2500:
        btc_d4 = resample_ohlcv(btc_df_5m, "4h")
        btc_d4["ef"] = ema(btc_d4["close"], sc.ema_fast)
        btc_d4["es"] = ema(btc_d4["close"], sc.ema_slow)
        bc4 = btc_d4.iloc[-1]
        btc_4h_bull = bool(bc4["ef"] > bc4["es"] and bc4["close"] > bc4["es"])
        btc_4h_bear = bool(bc4["ef"] < bc4["es"] and bc4["close"] < bc4["es"])
        btc_4h_label = "BULL" if btc_4h_bull else ("BEAR" if btc_4h_bear else "NEUTRAL")
    print(f"=== LIVE MARKET SCAN BOT V3 (UTC: {now_utc} | PT: {now_pt.strftime('%H:%M')} | {sess_label} | BTC 4H: {btc_4h_label}) ===")
    if not active_session:
        print("⏸️ New BUY/SELL alerts paused outside ESY hours; still tracking existing open positions 24/7.")
    if fg_text:
        print(f"Fear & Greed: {fg_text}")
    if news_list:
        print("Top News: " + " | ".join(news_list[:2]))

    triggered_signals: list[str] = []
    buy_syms: list[str] = []
    sell_syms: list[str] = []
    movers_24h: list[tuple[str, float]] = []
    summary_lines: list[str] = []
    position_lines: list[str] = []
    pos_by_pair = {p["pair"]: p for p in open_positions}

    for pid in pairs:
        df_5m = btc_df_5m if (pid == "BTC-USD" and len(btc_df_5m) >= 2500) else fetch_candles_5m(pid, days=12)
        if len(df_5m) < 2500:
            line = f"{pid:<9} | Insufficient data"
            print(line)
            summary_lines.append(line)
            continue

        d15 = resample_ohlcv(df_5m, "15min")
        d1h = resample_ohlcv(df_5m, "1h")
        d4h = resample_ohlcv(df_5m, "4h")

        d15["ema20"] = ema(d15["close"], 20)
        d15["ema50"] = ema(d15["close"], 50)
        d15["rsi"] = rsi(d15["close"], sc.rsi_period)
        d15["atr"] = atr(d15, sc.atr_period)
        d15["vol_ma"] = d15["volume"].rolling(sc.volume_ma_period, min_periods=5).mean()
        d15["vol_ratio"] = d15["volume"] / d15["vol_ma"].replace(0.0, np.nan)

        d1h["ef"] = ema(d1h["close"], sc.ema_fast)
        d1h["es"] = ema(d1h["close"], sc.ema_slow)
        d1h["adx"] = adx(d1h, sc.adx_period)
        d1h["atr"] = atr(d1h, sc.atr_period)
        d1h["rsi"] = rsi(d1h["close"], sc.rsi_period)
        d4h["ef"] = ema(d4h["close"], sc.ema_fast)
        d4h["es"] = ema(d4h["close"], sc.ema_slow)
        d4h["adx"] = adx(d4h, sc.adx_period)

        px = float(df_5m["close"].iloc[-1])

        # Check auto-tracked signals (opened automatically on past BUY/SELL alerts)
        if pid in auto_positions:
            auto_status = check_auto_position(pid, auto_positions[pid], px, float(d15['atr'].iloc[-1]), sc.trail_atr_mult, d1h, d4h, now_ts, ntfy_topic, stats=stats)
            if auto_status in ("CLOSED", "EXPIRED"):
                del auto_positions[pid]
            elif auto_status:
                position_lines.append(auto_status)

        fade_pos_key = f"FADE:{pid}"
        if fade_pos_key in auto_positions:
            f_status = check_auto_position(pid, auto_positions[fade_pos_key], px, float(d15['atr'].iloc[-1]), sc.trail_atr_mult, d1h, d4h, now_ts, ntfy_topic, stats=fade_stats, label_prefix="FADE ")
            if f_status in ("CLOSED", "EXPIRED"):
                del auto_positions[fade_pos_key]
            elif f_status:
                position_lines.append(f_status.replace("AUTO-TRACK", "FADE-TRACK"))

        # Check manual OPEN_POSITIONS if user added any
        if pid in pos_by_pair:
            status_msg, urgent_exit = check_open_position(pos_by_pair[pid], df_5m, d15, d1h, d4h, sc)
            print(f"  [POSITION] {status_msg}")
            position_lines.append(status_msg)
            if urgent_exit:
                key = f"EXIT:{pid}"
                if now_ts - state["alerts"].get(key, 0) > 3600:
                    send_ntfy_alert(f"{label_prefix}EXIT Alert: {pid}", status_msg, ntfy_topic, priority="urgent", tags="warning")
                    state["alerts"][key] = now_ts

        c4, c1 = d4h.iloc[-1], d1h.iloc[-1]
        cur, prev = d15.iloc[-1], d15.iloc[-2]
        chg_str = ""
        if len(df_5m) > 288:
            px_24h = float(df_5m["close"].iloc[-289])
            if px_24h > 0:
                chg_24h = (px - px_24h) / px_24h * 100.0
                movers_24h.append((pid, chg_24h))
                chg_str = f" ({chg_24h:+.1f}%)"

        # Compute 24h extension off 24h low/high (96 x 15m bars) for BotV3 Cap + Fade Mode
        low_24h = float(d15["low"].tail(96).min())
        high_24h = float(d15["high"].tail(96).max())
        ext_up_24h = ((px - low_24h) / low_24h * 100.0) if low_24h > 0 else 0.0
        ext_dn_24h = ((high_24h - px) / high_24h * 100.0) if high_24h > 0 else 0.0
        rsi_1h = float(c1["rsi"]) if not pd.isna(c1["rsi"]) else 50.0
        candle_id = str(cur["timestamp"])

        # --- BotV3 FADE REVERSAL MODE (runs 24/7; alerts use FADE-SHORT/FADE-LONG so PC bot ignores them) ---
        fade_short = (
            btc_4h_bear
            and ext_up_24h >= sc.fade_min_ext_pct
            and rsi_1h >= sc.fade_rsi_1h_short
            and prev["close"] >= prev["ema20"]
            and cur["close"] < cur["open"]
            and cur["close"] < cur["ema20"]
        )
        fade_long = (
            btc_4h_bull
            and ext_dn_24h >= sc.fade_min_ext_pct
            and rsi_1h <= sc.fade_rsi_1h_long
            and prev["close"] <= prev["ema20"]
            and cur["close"] > cur["open"]
            and cur["close"] > cur["ema20"]
        )
        if fade_short or fade_long:
            f_side = "SHORT" if fade_short else "LONG"
            f_tag = "FADE-SHORT" if fade_short else "FADE-LONG"
            sd = float(cur["atr"]) * sc.sl_atr_mult
            sz = calc_btcc_size(px, sd, balance, risk_pct, leverage)
            eta1, eta2 = estimate_tp_eta(d15, "SELL" if fade_short else "BUY", sc.sl_atr_mult, sc.tp1_rr, sc.tp2_rr, float(c1["adx"]))
            est_loss = sz["qty"] * sd
            est_tp1 = (sz["qty"] * 0.5) * (sd * sc.tp1_rr)
            est_tp2_tot = est_tp1 + (sz["qty"] * 0.5) * (sd * sc.tp2_rr)
            f_tp1 = (px - sd * sc.tp1_rr) if fade_short else (px + sd * sc.tp1_rr)
            f_sl = (px + sd) if fade_short else (px - sd)
            f_tp2 = (px - sd * sc.tp2_rr) if fade_short else (px + sd * sc.tp2_rr)
            reason = (
                f"BTC 4H Bear + +{ext_up_24h:.1f}% 24h pump + 1H RSI {rsi_1h:.0f} + <15m EMA20"
                if fade_short
                else f"BTC 4H Bull + -{ext_dn_24h:.1f}% 24h dip + 1H RSI {rsi_1h:.0f} + >15m EMA20"
            )
            f_msg = (
                f"⚡ {f_tag} {pid} @ {fmt_px(px)}\n"
                f"Reason: {reason}\n"
                f"1) USDT: {sz['notional']:.2f}\n"
                f"2) TP1:  {fmt_raw(f_tp1)}\n"
                f"3) SL:   {fmt_raw(f_sl)}\n"
                f"TP2:     {fmt_raw(f_tp2)}\n"
                f"Est: TP1 +${est_tp1:,.2f} | TP2 +${est_tp2_tot:,.2f} | SL -${est_loss:,.2f}\n"
                f"TP1 ETA: {eta1}\n"
                f"TP2 ETA: {eta2}"
            )
            print(f"{pid:<9} | ⚡ >>> {f_tag} @ {fmt_px(px)} ({reason}) <<<")
            triggered_signals.append(f_msg)
            if fade_pos_key not in auto_positions or auto_positions[fade_pos_key]["side"] != f_side:
                auto_positions[fade_pos_key] = {
                    "pair": pid,
                    "side": f_side,
                    "entry": px,
                    "sl": f_sl,
                    "tp1": f_tp1,
                    "tp2": f_tp2,
                    "tp1_hit": False,
                    "opened_ts": now_ts,
                    "is_fade": True,
                }
            f_key = f"{f_tag}:{pid}"
            if state["alerts"].get(f_key) != candle_id:
                send_ntfy_alert(
                    f"BotV3 {f_tag}: {pid}",
                    f_msg,
                    ntfy_topic,
                    priority="high",
                    tags="zap,rotating_light" if fade_short else "zap,chart_with_upwards_trend",
                )
                state["alerts"][f_key] = candle_id
                state["alerts"][f"{f_key}_ts"] = now_ts
            continue

        if not active_session:
            line = f"{pid:<9} | {fmt_px(px):>10}{chg_str:<8} | ⏸️ PAUSED (Outside ESY hours)"
            print(line)
            summary_lines.append(f"{pid}: ⏸️ PAUSED ({fmt_px(px)})")
            continue

        if pd.isna(c1["adx"]) or c1["adx"] < sc.adx1_min_trend or pd.isna(c4["adx"]) or c4["adx"] < sc.adx4_min_trend:
            line = f"{pid:<9} | {fmt_px(px):>10}{chg_str:<8} | 🟡 WAIT (Low trend: 1H ADX {c1['adx']:.1f}, 4H ADX {c4['adx']:.1f})"
            print(line)
            summary_lines.append(f"{pid}: 🟡 WAIT - SIDEWAYS ({fmt_px(px)}, ADX {c1['adx']:.0f})")
            continue

        bull = c4["ef"] > c4["es"] and c4["close"] > c4["es"] and c1["ef"] > c1["es"] and c1["close"] > c1["ef"]
        bear = c4["ef"] < c4["es"] and c4["close"] < c4["es"] and c1["ef"] < c1["es"] and c1["close"] < c1["ef"]
        if not (bull or bear):
            line = f"{pid:<9} | {fmt_px(px):>10}{chg_str:<8} | 🟡 WAIT (4H & 1H EMAs not aligned, 1H ADX {c1['adx']:.1f})"
            print(line)
            summary_lines.append(f"{pid}: 🟡 WAIT ({fmt_px(px)}, EMAs unaligned)")
            continue

        vol_ok = max(cur["vol_ratio"], prev["vol_ratio"]) >= sc.volume_spike_mult
        coin_sym = pid.split("-")[0]

        if bull:
            if not btc_4h_bull:
                line = f"{pid:<9} | {fmt_px(px):>10}{chg_str:<8} | ⏸️ WAIT (BULL, waiting for BTC 4H BULL alignment)"
                print(line)
                summary_lines.append(f"{pid}: ⏸️ WAIT (BTC 4H {btc_4h_label})")
                continue
            pullback = (
                prev["low"] <= prev["ema50"] * (1.0 + sc.pullback_tol)
                or cur["low"] <= cur["ema50"] * (1.0 + sc.pullback_tol)
            )
            resume = cur["close"] > cur["open"] and cur["close"] > cur["ema20"] and sc.rsi_long_min <= cur["rsi"] <= sc.rsi_long_max
            if pullback and resume and vol_ok and ext_up_24h > sc.max_ext_24h_pct:
                line = f"{pid:<9} | {fmt_px(px):>10}{chg_str:<8} | ⏸️ SKIP BUY (Extended +{ext_up_24h:.1f}% > {sc.max_ext_24h_pct:.0f}% 24h cap)"
                print(line)
                summary_lines.append(f"{pid}: ⏸️ SKIP BUY (Extended +{ext_up_24h:.1f}%)")
            elif pullback and resume and vol_ok:
                sd = float(cur["atr"]) * sc.sl_atr_mult
                sz = calc_btcc_size(px, sd, balance, risk_pct, leverage)
                eta1, eta2 = estimate_tp_eta(d15, "BUY", sc.sl_atr_mult, sc.tp1_rr, sc.tp2_rr, float(c1["adx"]))
                est_loss = sz["qty"] * sd
                est_tp1 = (sz["qty"] * 0.5) * (sd * sc.tp1_rr)
                est_tp2_tot = est_tp1 + (sz["qty"] * 0.5) * (sd * sc.tp2_rr)
                msg = (
                    f"🟢 BUY {pid} @ {fmt_px(px)}\n"
                    f"1) USDT: {sz['notional']:.2f}\n"
                    f"2) TP1:  {fmt_raw(px + sd * sc.tp1_rr)}\n"
                    f"3) SL:   {fmt_raw(px - sd)}\n"
                    f"TP2:     {fmt_raw(px + sd * sc.tp2_rr)}\n"
                    f"Est: TP1 +${est_tp1:,.2f} | TP2 +${est_tp2_tot:,.2f} | SL -${est_loss:,.2f}\n"
                    f"TP1 ETA: {eta1}\n"
                    f"TP2 ETA: {eta2}"
                )
                print(f"{pid:<9} | 🟢 >>> BUY SIGNAL @ {fmt_px(px)} <<<")
                buy_syms.append(pid)
                if fg_text:
                    msg += f"\nMood: {fg_text}"
                if news_list:
                    msg += "\nNews: " + news_list[0]
                triggered_signals.append(msg)
                if pid not in auto_positions or auto_positions[pid]["side"] != "LONG":
                    auto_positions[pid] = {
                        "pair": pid,
                        "side": "LONG",
                        "entry": px,
                        "sl": px - sd,
                        "tp1": px + sd * sc.tp1_rr,
                        "tp2": px + sd * sc.tp2_rr,
                        "tp1_hit": False,
                        "opened_ts": now_ts,
                    }
                key = f"BUY:{pid}"
                if state["alerts"].get(key) != candle_id:
                    send_ntfy_alert(f"BUY Signal: {pid}", msg, ntfy_topic, priority="urgent", tags="green_circle,chart_with_upwards_trend,moneybag")
                    state["alerts"][key] = candle_id
                    state["alerts"][f"{key}_ts"] = now_ts
            else:
                line = f"{pid:<9} | {fmt_px(px):>10}{chg_str:<8} | 🟡 WAIT (BULL trend, waiting for 15m EMA20/50 pullback | RSI {cur['rsi']:.1f})"
                print(line)
                summary_lines.append(f"{pid}: 🟡 WAIT - BULL ({fmt_px(px)}, RSI {cur['rsi']:.0f})")
        else:
            if not btc_4h_bear:
                line = f"{pid:<9} | {fmt_px(px):>10}{chg_str:<8} | ⏸️ WAIT (BEAR, waiting for BTC 4H BEAR alignment)"
                print(line)
                summary_lines.append(f"{pid}: ⏸️ WAIT (BTC 4H {btc_4h_label})")
                continue
            pullback = (
                prev["high"] >= prev["ema50"] * (1.0 - sc.pullback_tol)
                or cur["high"] >= cur["ema50"] * (1.0 - sc.pullback_tol)
            )
            resume = cur["close"] < cur["open"] and cur["close"] < cur["ema20"] and sc.rsi_short_min <= cur["rsi"] <= sc.rsi_short_max
            if pullback and resume and vol_ok and ext_dn_24h > sc.max_ext_24h_pct:
                line = f"{pid:<9} | {fmt_px(px):>10}{chg_str:<8} | ⏸️ SKIP SELL (Extended -{ext_dn_24h:.1f}% > {sc.max_ext_24h_pct:.0f}% 24h cap)"
                print(line)
                summary_lines.append(f"{pid}: ⏸️ SKIP SELL (Extended -{ext_dn_24h:.1f}%)")
            elif pullback and resume and vol_ok:
                sd = float(cur["atr"]) * sc.sl_atr_mult
                sz = calc_btcc_size(px, sd, balance, risk_pct, leverage)
                eta1, eta2 = estimate_tp_eta(d15, "SELL", sc.sl_atr_mult, sc.tp1_rr, sc.tp2_rr, float(c1["adx"]))
                est_loss = sz["qty"] * sd
                est_tp1 = (sz["qty"] * 0.5) * (sd * sc.tp1_rr)
                est_tp2_tot = est_tp1 + (sz["qty"] * 0.5) * (sd * sc.tp2_rr)
                msg = (
                    f"🔴 SELL {pid} @ {fmt_px(px)}\n"
                    f"1) USDT: {sz['notional']:.2f}\n"
                    f"2) TP1:  {fmt_raw(px - sd * sc.tp1_rr)}\n"
                    f"3) SL:   {fmt_raw(px + sd)}\n"
                    f"TP2:     {fmt_raw(px - sd * sc.tp2_rr)}\n"
                    f"Est: TP1 +${est_tp1:,.2f} | TP2 +${est_tp2_tot:,.2f} | SL -${est_loss:,.2f}\n"
                    f"TP1 ETA: {eta1}\n"
                    f"TP2 ETA: {eta2}"
                )
                print(f"{pid:<9} | 🔴 >>> SELL SIGNAL @ {fmt_px(px)} <<<")
                sell_syms.append(pid)
                if fg_text:
                    msg += f"\nMood: {fg_text}"
                if news_list:
                    msg += "\nNews: " + news_list[0]
                triggered_signals.append(msg)
                if pid not in auto_positions or auto_positions[pid]["side"] != "SHORT":
                    auto_positions[pid] = {
                        "pair": pid,
                        "side": "SHORT",
                        "entry": px,
                        "sl": px + sd,
                        "tp1": px - sd * sc.tp1_rr,
                        "tp2": px - sd * sc.tp2_rr,
                        "tp1_hit": False,
                        "opened_ts": now_ts,
                    }
                key = f"SELL:{pid}"
                if state["alerts"].get(key) != candle_id:
                    send_ntfy_alert(f"SELL Signal: {pid}", msg, ntfy_topic, priority="urgent", tags="red_circle,chart_with_downwards_trend,moneybag")
                    state["alerts"][key] = candle_id
                    state["alerts"][f"{key}_ts"] = now_ts
            else:
                line = f"{pid:<9} | {fmt_px(px):>10}{chg_str:<8} | 🟡 WAIT (BEAR trend, waiting for 15m EMA20/50 bounce | RSI {cur['rsi']:.1f})"
                print(line)
                summary_lines.append(f"{pid}: 🟡 WAIT - BEAR ({fmt_px(px)}, RSI {cur['rsi']:.0f})")

    movers_block = ""
    if movers_24h:
        movers_sorted = sorted(movers_24h, key=lambda x: x[1], reverse=True)
        top_up = ", ".join(f"{s.split('-')[0]} {c:+.1f}%" for s, c in movers_sorted[:2])
        top_dn = ", ".join(f"{s.split('-')[0]} {c:+.1f}%" for s, c in movers_sorted[-2:])
        movers_block = f"24h Movers: Up [{top_up}] | Down [{top_dn}]"
        print(movers_block)

    # No trade caps or correlated alert limits — every qualifying coin alerts immediately

    sb_text = format_scoreboard(stats)
    fade_sb_text = format_fade_scoreboard(fade_stats)
    print(sb_text)
    print(fade_sb_text)
    extra_context = [sb_text, fade_sb_text]
    if fg_text:
        extra_context.append(f"Fear & Greed: {fg_text}")
    if movers_block:
        extra_context.append(movers_block)
    if news_list:
        extra_context.append("Headlines:\n- " + "\n- ".join(news_list))
    context_str = ("\n\n" + "\n".join(extra_context)) if extra_context else ""

    if is_morning_window:
        body = "\n".join(summary_lines) + context_str
        if position_lines:
            body += "\n\nOpen Positions:\n" + "\n".join(position_lines)
        send_ntfy_alert(
            title=f"Good Morning Crypto Scan ({now_pt.strftime('%b %d')})",
            message=body,
            topic=ntfy_topic,
            priority="default",
            tags="sunrise",
        )
        state["last_morning_date"] = today_pt

    if send_test_alert and not triggered_signals:
        body = "No BUY/SELL signals right now. Current market:\n" + "\n".join(summary_lines) + context_str
        if position_lines:
            body += "\n\nOpen Positions:\n" + "\n".join(position_lines)
        send_ntfy_alert(
            title="Crypto Bot V0 Test Scan OK",
            message=body,
            topic=ntfy_topic,
            priority="default",
            tags="white_check_mark",
        )

    save_state(state)


if __name__ == "__main__":
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    test_flag = os.environ.get("SEND_TEST_ALERT", "false").strip().lower() == "true"
    scan_live_signals(ntfy_topic=topic, send_test_alert=test_flag)
