import os
import json
from datetime import datetime, timezone
import requests
import numpy as np

# --- CONFIGURATION & SECRETS ---
TD_API_KEY = os.environ.get("TWELVE_DATA_API_KEY", "").strip()
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "").strip()
CALENDAR_URL = os.environ.get("ECONOMIC_CALENDAR_URL", "").strip()
STATE_FILE = "bot_state.json"

WEEKDAY_SYMBOLS = [
    s.strip()
    for s in os.environ.get("WEEKDAY_SYMBOLS", "EUR/USD,GBP/USD,XAU/USD").split(",")
    if s.strip()
]
WEEKEND_SYMBOLS = [
    s.strip()
    for s in os.environ.get("WEEKEND_SYMBOLS", "BTC/USD").split(",")
    if s.strip()
]

# Risk & Account Parameters (Intraday: 1% risk/trade, 3-4% daily cap, 3-5 trades/day)
ACCOUNT_BALANCE = float(os.environ.get("ACCOUNT_BALANCE", "100.0"))
BASE_RISK_PCT = float(os.environ.get("BASE_RISK_PCT", "1.0"))
DAILY_DD_LIMIT_PCT = float(os.environ.get("DAILY_DD_LIMIT_PCT", "3.0"))
MIN_DAILY_TRADES = int(os.environ.get("MIN_DAILY_TRADES", "3"))
MAX_DAILY_TRADES = int(os.environ.get("MAX_DAILY_TRADES", "5"))


def is_weekend_window(now_utc: datetime | None = None) -> bool:
    now = now_utc or datetime.now(timezone.utc)
    wd = now.weekday()  # Mon=0 ... Fri=4, Sat=5, Sun=6
    mins = now.hour * 60 + now.minute
    if wd == 5:
        return True
    if wd == 4 and mins >= 22 * 60:
        return True
    if wd == 6 and mins < 23 * 60:
        return True
    return False


def get_active_symbols(now_utc: datetime | None = None) -> list[str]:
    return WEEKEND_SYMBOLS if is_weekend_window(now_utc) else WEEKDAY_SYMBOLS


def parse_candle_utc(dt_str: str) -> datetime | None:
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(dt_str, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def is_candle_fresh(candles: list[dict], max_age_seconds: int = 1800) -> bool:
    if not candles:
        return False
    dt = parse_candle_utc(candles[-1].get("datetime", ""))
    if not dt:
        return True
    age = (datetime.now(timezone.utc) - dt).total_seconds()
    return age <= max_age_seconds


def format_streak(streak: list[str]) -> str:
    return "".join(streak[-5:]) if streak else "NONE"


def load_state() -> dict:
    default_state = {
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "daily_dd_pct": 0.0,
        "daily_trades": 0,
        "consecutive_losses": 0,
        "streak": [],
        "last_trade_risk_ok": True,
        "last_breach_reason": "",
        "symbols": {},
    }
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                for k, v in default_state.items():
                    data.setdefault(k, v)
                return data
        except Exception:
            pass
    return default_state


def save_state(state: dict) -> None:
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def send_ntfy(
    title: str,
    body: str,
    priority: str = "default",
    tags: str = "chart_with_upwards_trend",
) -> None:
    if not NTFY_TOPIC:
        print(f"[DRY RUN] {title}\n{body}\n")
        return
    url = f"https://ntfy.sh/{NTFY_TOPIC}"
    headers = {
        "Title": title[:250],
        "Priority": priority,
        "Tags": tags,
    }
    resp = requests.post(url, data=body.encode("utf-8"), headers=headers, timeout=15)
    resp.raise_for_status()


def fetch_candles(symbol: str, interval: str, outputsize: int = 90) -> list[dict]:
    if not TD_API_KEY:
        raise ValueError("Missing TWELVE_DATA_API_KEY environment variable.")
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": TD_API_KEY,
        "format": "JSON",
        "timezone": "UTC",
    }
    resp = requests.get(url, params=params, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    if data.get("status") != "ok" or "values" not in data:
        raise RuntimeError(f"Twelve Data API Error ({interval}): {data}")
    candles = []
    for row in reversed(data["values"]):
        candles.append({
            "datetime": row["datetime"],
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": float(row.get("volume", 1.0) or 1.0),
        })
    return candles


def check_economic_calendar(now_utc: datetime) -> list[dict]:
    """Checks high-impact macro release windows & optional JSON calendar feed."""
    events = []
    # Built-in high-impact USD NFP check (First Friday of month around 13:30 UTC)
    if now_utc.weekday() == 4 and 1 <= now_utc.day <= 7:
        mins = now_utc.hour * 60 + now_utc.minute
        if abs(mins - (13 * 60 + 30)) <= 45:
            events.append({
                "currency": "USD",
                "title": "US Non-Farm Payrolls (NFP) Window",
                "impact": "HIGH",
                "guidance": "Stand aside during spike/spread widening; wait for post-release structure & confirmed candle close.",
            })

    if CALENDAR_URL:
        try:
            resp = requests.get(CALENDAR_URL, timeout=15)
            resp.raise_for_status()
            payload = resp.json()
            items = payload if isinstance(payload, list) else payload.get("events", [])
            for ev in items:
                impact = str(ev.get("impact", "")).upper()
                ccy = str(ev.get("currency", ev.get("country", ""))).upper()
                if impact in {"HIGH", "RED", "3"} and ccy in {"USD", "EUR", "GBP"}:
                    events.append({
                        "currency": ccy,
                        "title": str(ev.get("title", ev.get("event", "High-Impact Release"))),
                        "impact": "HIGH",
                        "guidance": "Expect liquidity sweep & volatility; reduce exposure or wait for confirmation.",
                    })
        except Exception as e:
            print(f"[CALENDAR] Feed check skipped: {e}")
    return events


def get_session_context(now_utc: datetime) -> tuple[str, str]:
    h = now_utc.hour
    if 0 <= h < 7:
        return ("ASIAN SESSION", "Range accumulation; mark session highs/lows for intraday liquidity sweeps.")
    elif 7 <= h < 12:
        return ("LONDON SESSION", "Prime intraday manipulation & expansion window; watch H1/15m key levels.")
    elif 12 <= h < 16:
        return ("LONDON/NY OVERLAP", "Peak intraday liquidity & news risk; require clean structure confirmation.")
    elif 16 <= h < 21:
        return ("NEW YORK SESSION", "NY continuation or reversal off key levels; respect daily trade & DD limits.")
    return ("ROLLOVER / LOW LIQUIDITY", "Thin liquidity window; avoid chasing unconfirmed moves.")


def calc_atr(candles: list[dict], period: int = 14) -> float:
    if len(candles) < period + 1:
        return max(candles[-1]["high"] - candles[-1]["low"], 1e-4)
    trs = []
    for i in range(1, len(candles)):
        h, l, pc = candles[i]["high"], candles[i]["low"], candles[i - 1]["close"]
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    return float(np.mean(trs[-period:]))


def calc_ema(values: list[float], period: int) -> float:
    arr = np.array(values, dtype=float)
    if len(arr) < period:
        return float(np.mean(arr))
    alpha = 2.0 / (period + 1.0)
    ema = arr[0]
    for v in arr[1:]:
        ema = alpha * v + (1.0 - alpha) * ema
    return float(ema)


def calc_frvp_poc(candles: list[dict], bins: int = 40) -> float:
    if not candles:
        return 0.0
    lows = np.array([c["low"] for c in candles], dtype=float)
    highs = np.array([c["high"] for c in candles], dtype=float)
    vols = np.array([c["volume"] for c in candles], dtype=float)
    r_low, r_high = float(lows.min()), float(highs.max())
    if r_high <= r_low:
        return float(candles[-1]["close"])
    step = (r_high - r_low) / bins
    hist = np.zeros(bins, dtype=float)
    for lo, hi, v in zip(lows, highs, vols):
        i0 = max(0, min(bins - 1, int((lo - r_low) / step)))
        i1 = max(0, min(bins - 1, int((hi - r_low) / step)))
        hist[i0 : i1 + 1] += v / max(1, i1 - i0 + 1)
    poc_idx = int(np.argmax(hist))
    return r_low + (poc_idx + 0.5) * step


def find_swings(candles: list[dict], k: int = 3) -> tuple[list[float], list[float]]:
    swing_highs, swing_lows = [], []
    for i in range(k, len(candles) - k):
        h = candles[i]["high"]
        l = candles[i]["low"]
        if all(h > candles[i - j]["high"] and h > candles[i + j]["high"] for j in range(1, k + 1)):
            swing_highs.append(h)
        if all(l < candles[i - j]["low"] and l < candles[i + j]["low"] for j in range(1, k + 1)):
            swing_lows.append(l)
    return swing_highs, swing_lows


def detect_key_zone(c60: list[dict], c15: list[dict], atr15: float) -> dict | None:
    """Detects newly formed H1/15m structural support or resistance zone."""
    h60, l60 = find_swings(c60[:-1], k=2)
    h15, l15 = find_swings(c15[:-1], k=3)
    pad = max(atr15 * 0.4, 1e-4)

    if l60 and l15:
        zone_low = min(l60[-1], l15[-1])
        zone_high = max(l60[-1], l15[-1]) + pad * 0.5
        if abs(zone_high - zone_low) <= atr15 * 3.5:
            return {"kind": "SUPPORT", "tf": "H1/15m", "low": zone_low, "high": zone_high}

    if h60 and h15:
        zone_low = min(h60[-1], h15[-1]) - pad * 0.5
        zone_high = max(h60[-1], h15[-1])
        if abs(zone_high - zone_low) <= atr15 * 3.5:
            return {"kind": "RESISTANCE", "tf": "H1/15m", "low": zone_low, "high": zone_high}

    return None


def detect_active_fvg(candles: list[dict], lookback: int = 10) -> dict | None:
    curr_low = candles[-1]["low"]
    curr_high = candles[-1]["high"]
    start_idx = max(2, len(candles) - lookback)
    for idx in range(len(candles) - 1, start_idx - 1, -1):
        c1, c3 = candles[idx - 2], candles[idx]
        if c3["low"] > c1["high"]:
            bottom, top = c1["high"], c3["low"]
            if curr_low >= bottom:
                return {"type": "BULLISH_FVG", "bottom": bottom, "top": top}
        elif c3["high"] < c1["low"]:
            bottom, top = c3["high"], c1["low"]
            if curr_high <= top:
                return {"type": "BEARISH_FVG", "bottom": bottom, "top": top}
    return None


def detect_active_order_block(candles: list[dict], atr: float) -> dict | None:
    curr_close = candles[-1]["close"]
    for idx in range(len(candles) - 2, max(2, len(candles) - 16), -1):
        imp = candles[idx]
        prev = candles[idx - 1]
        body = abs(imp["close"] - imp["open"])
        if body >= 1.3 * atr:
            if imp["close"] > imp["open"] and prev["close"] < prev["open"]:
                if curr_close >= prev["low"]:
                    return {"type": "BULLISH_OB", "low": prev["low"], "high": prev["high"]}
            elif imp["close"] < imp["open"] and prev["close"] > prev["open"]:
                if curr_close <= prev["high"]:
                    return {"type": "BEARISH_OB", "low": prev["low"], "high": prev["high"]}
    return None


def analyze_market(
    symbol: str,
    c15: list[dict],
    c60: list[dict],
    state: dict,
    sym_state: dict,
    news_events: list[dict],
) -> list[dict]:
    alerts = []
    now_utc = datetime.now(timezone.utc)
    today_str = now_utc.strftime("%Y-%m-%d")

    if state.get("date") != today_str:
        state["date"] = today_str
        state["daily_dd_pct"] = 0.0
        state["daily_trades"] = 0
        state["consecutive_losses"] = 0
        state["last_trade_risk_ok"] = True
        state["last_breach_reason"] = ""

    curr = c15[-1]
    prev = c15[-2]
    price = curr["close"]
    atr15 = calc_atr(c15, 14)
    tol = 0.25 * atr15
    streak_str = format_streak(state.get("streak", []))

    # 1. Session & HTF Bias
    session_name, session_note = get_session_context(now_utc)
    closes_60 = [c["close"] for c in c60]
    ema20_60 = calc_ema(closes_60, 20)
    ema50_60 = calc_ema(closes_60, 50)
    htf_bias = (
        "BULLISH"
        if ema20_60 > ema50_60 and closes_60[-1] > ema20_60
        else ("BEARISH" if ema20_60 < ema50_60 and closes_60[-1] < ema20_60 else "RANGING")
    )

    # 2. Risk Guardrails & Breach Alerting
    daily_dd = float(state.get("daily_dd_pct", 0.0))
    daily_trades = int(state.get("daily_trades", 0))
    dd_breached = daily_dd >= DAILY_DD_LIMIT_PCT
    trades_breached = daily_trades >= MAX_DAILY_TRADES
    risk_breach_flagged = (not state.get("last_trade_risk_ok", True)) or dd_breached or trades_breached

    if risk_breach_flagged and not sym_state.get("breach_alerted_today"):
        sym_state["breach_alerted_today"] = True
        reason = state.get("last_breach_reason") or (
            f"Daily DD {daily_dd:.1f}% >= {DAILY_DD_LIMIT_PCT:.1f}%"
            if dd_breached
            else f"Daily trades {daily_trades} >= {MAX_DAILY_TRADES}"
        )
        alerts.append({
            "title": f"RISK GUARD ALERT ({symbol}) | Streak: {streak_str}",
            "body": (
                f"[{symbol} | RISK & DISCIPLINE GUARD]\n"
                f"• Status: {reason}\n"
                f"• Rules: {BASE_RISK_PCT:.1f}%/trade | {DAILY_DD_LIMIT_PCT:.1f}% daily cap | {MIN_DAILY_TRADES}-{MAX_DAILY_TRADES} trades/day\n"
                f"• Today: {daily_trades} trades | {daily_dd:.1f}% DD | Streak: {streak_str}"
            ),
            "priority": "urgent",
            "tags": "warning,rotating_light",
        })

    backup_mode = (daily_dd >= DAILY_DD_LIMIT_PCT * 0.6) or (state.get("consecutive_losses", 0) >= 2)
    active_risk_pct = round(BASE_RISK_PCT * 0.5, 2) if backup_mode else BASE_RISK_PCT
    risk_dollars = round(ACCOUNT_BALANCE * (active_risk_pct / 100.0), 2)
    mode_tag = (
        f"BACKUP MODE (Risk {active_risk_pct}% / ${risk_dollars} | Cap {DAILY_DD_LIMIT_PCT}% | Trades {daily_trades}/{MAX_DAILY_TRADES} | {streak_str})"
        if backup_mode
        else f"INTRADAY RISK (Risk {active_risk_pct}% / ${risk_dollars} | Cap {DAILY_DD_LIMIT_PCT}% | Trades {daily_trades}/{MAX_DAILY_TRADES} | {streak_str})"
    )

    # 3. Economic Calendar / News Alert
    for ev in news_events:
        ev_key = f"{ev['currency']}:{ev['title']}:{today_str}"
        if ev_key != sym_state.get("last_news_key"):
            sym_state["last_news_key"] = ev_key
            alerts.append({
                "title": f"HIGH-IMPACT NEWS ({ev['currency']}) | {symbol}",
                "body": (
                    f"[{symbol} | FUNDAMENTAL & NEWS ALERT]\n"
                    f"• Event: {ev['title']} ({ev['impact']})\n"
                    f"• Action: {ev['guidance']}\n"
                    f"• Risk: {mode_tag}"
                ),
                "priority": "high",
                "tags": "loudspeaker,warning",
            })

    # 4. Key Structural Level Update (H1/15m Support/Resistance)
    key_zone = detect_key_zone(c60, c15, atr15)
    if key_zone:
        z_zone_key = f"{key_zone['kind']}@{round(key_zone['low'], 2)}-{round(key_zone['high'], 2)}"
        if z_zone_key != sym_state.get("last_key_zone"):
            sym_state["last_key_zone"] = z_zone_key
            alerts.append({
                "title": f"{symbol}: {key_zone['tf']} {key_zone['kind']} {key_zone['low']:.2f} - {key_zone['high']:.2f}",
                "body": (
                    f"[{symbol} | {session_name} | KEY STRUCTURE LEVEL]\n"
                    f"• Zone Formed: {key_zone['tf']} {key_zone['kind']} at {key_zone['low']:.2f} to {key_zone['high']:.2f}\n"
                    f"• Current Price: {price:.2f} | HTF Bias: {htf_bias}\n"
                    f"• Action: Wait for price reaction & confirmed candle close before entry.\n"
                    f"• Risk: {mode_tag}"
                ),
                "priority": "default",
                "tags": "triangular_ruler",
            })

    # 5. Sweeps, Structure & Active Zones
    lookback_8 = c15[-9:-1]
    prior_8_high = max(c["high"] for c in lookback_8)
    prior_8_low = min(c["low"] for c in lookback_8)
    sweep_type = None
    sweep_level = None
    if curr["high"] > prior_8_high:
        sweep_type = "BEARISH_MANIPULATION" if curr["close"] < prior_8_high else "BULLISH_EXPANSION"
        sweep_level = prior_8_high
    elif curr["low"] < prior_8_low:
        sweep_type = "BULLISH_MANIPULATION" if curr["close"] > prior_8_low else "BEARISH_EXPANSION"
        sweep_level = prior_8_low

    swing_highs, swing_lows = find_swings(c15[:-1], k=3)
    last_sh = swing_highs[-1] if swing_highs else prior_8_high
    last_sl = swing_lows[-1] if swing_lows else prior_8_low
    structure_event = None
    structure_level = None
    recent_closes = [c["close"] for c in c15[-10:-1]]

    if curr["close"] > last_sh and prev["close"] <= last_sh:
        structure_event = "SUPPLY_BROKEN_BULL_MSS"
        structure_level = last_sh
    elif curr["close"] < last_sl and prev["close"] >= last_sl:
        structure_event = "DEMAND_BROKEN_BEAR_MSS"
        structure_level = last_sl
    elif any(cl > last_sh for cl in recent_closes) and abs(curr["low"] - last_sh) <= tol and curr["close"] >= last_sh - tol * 0.5:
        structure_event = "BROKEN_SUPPLY_RETEST"
        structure_level = last_sh
    elif any(cl < last_sl for cl in recent_closes) and abs(curr["high"] - last_sl) <= tol and curr["close"] <= last_sl + tol * 0.5:
        structure_event = "BROKEN_DEMAND_RETEST"
        structure_level = last_sl

    poc = calc_frvp_poc(c15[-50:], bins=40)
    fvg = detect_active_fvg(c15, lookback=10)
    ob = detect_active_order_block(c15, atr15)
    zone_event = None
    if fvg and (fvg["bottom"] - tol * 0.3) <= price <= (fvg["top"] + tol * 0.3):
        zone_event = fvg["type"]
    elif ob and (ob["low"] - tol * 0.3) <= price <= (ob["high"] + tol * 0.3):
        zone_event = f"{ob['type']}_MITIGATION"
    elif abs(price - poc) <= tol * 0.6:
        zone_event = "FRVP_POC_TAP"

    # 6. Confirmed Buy / Sell Signals with Structure SL & 1:2 / 1:3 R:R
    if dd_breached or trades_breached:
        return alerts

    bull_confirmed = (curr["close"] > curr["open"]) and (
        structure_event in {"SUPPLY_BROKEN_BULL_MSS", "BROKEN_SUPPLY_RETEST"}
        or sweep_type in {"BULLISH_MANIPULATION", "BULLISH_EXPANSION"}
    )
    bear_confirmed = (curr["close"] < curr["open"]) and (
        structure_event in {"DEMAND_BROKEN_BEAR_MSS", "BROKEN_DEMAND_RETEST"}
        or sweep_type in {"BEARISH_MANIPULATION", "BEARISH_EXPANSION"}
    )

    bull_score = sum([
        htf_bias == "BULLISH",
        sweep_type in {"BULLISH_MANIPULATION", "BULLISH_EXPANSION"},
        structure_event in {"SUPPLY_BROKEN_BULL_MSS", "BROKEN_SUPPLY_RETEST"},
        zone_event in {"BULLISH_FVG", "BULLISH_OB_MITIGATION"} or price > poc,
        session_name in {"LONDON SESSION", "LONDON/NY OVERLAP", "NEW YORK SESSION"} or is_weekend_window(now_utc),
    ])
    bear_score = sum([
        htf_bias == "BEARISH",
        sweep_type in {"BEARISH_MANIPULATION", "BEARISH_EXPANSION"},
        structure_event in {"DEMAND_BROKEN_BEAR_MSS", "BROKEN_DEMAND_RETEST"},
        zone_event in {"BEARISH_FVG", "BEARISH_OB_MITIGATION"} or price < poc,
        session_name in {"LONDON SESSION", "LONDON/NY OVERLAP", "NEW YORK SESSION"} or is_weekend_window(now_utc),
    ])

    required_score = 4 if backup_mode else 3
    struct_sl_anchor = min(last_sl, curr["low"]) - (atr15 * 0.25)
    struct_sh_anchor = max(last_sh, curr["high"]) + (atr15 * 0.25)

    if bull_confirmed and bull_score >= required_score and bull_score > bear_score:
        sl = min(struct_sl_anchor, price - atr15 * 0.5)
        risk_dist = max(price - sl, atr15 * 0.5, 1e-4)
        tp1_1to2 = price + risk_dist * 2.0
        tp2_1to3 = price + risk_dist * 3.0
        sig_key = f"BUY@{round(price, 2)}"
        if sig_key != sym_state.get("last_signal_key"):
            sym_state["last_signal_key"] = sig_key
            alerts.append({
                "title": f"CONFIRMED BUY {symbol} @ {price:.2f} ({bull_score}/5 | 1:2-1:3)",
                "body": (
                    f"[{symbol} | {session_name} | CONFIRMED BUY]\n"
                    f"• Entry: {price:.2f} | SL: {sl:.2f} (1:1 Risk = {risk_dist:.2f})\n"
                    f"• TP1 (1:2): {tp1_1to2:.2f} | TP2 (1:3): {tp2_1to3:.2f}\n"
                    f"• Confluence ({bull_score}/5): HTF={htf_bias} | Sweep={sweep_type or 'None'} | Struct={structure_event or 'None'}\n"
                    f"• Risk & Streak: {mode_tag}"
                ),
                "priority": "high",
                "tags": "rocket,green_circle",
            })

    elif bear_confirmed and bear_score >= required_score and bear_score > bull_score:
        sl = max(struct_sh_anchor, price + atr15 * 0.5)
        risk_dist = max(sl - price, atr15 * 0.5, 1e-4)
        tp1_1to2 = price - risk_dist * 2.0
        tp2_1to3 = price - risk_dist * 3.0
        sig_key = f"SELL@{round(price, 2)}"
        if sig_key != sym_state.get("last_signal_key"):
            sym_state["last_signal_key"] = sig_key
            alerts.append({
                "title": f"CONFIRMED SELL {symbol} @ {price:.2f} ({bear_score}/5 | 1:2-1:3)",
                "body": (
                    f"[{symbol} | {session_name} | CONFIRMED SELL]\n"
                    f"• Entry: {price:.2f} | SL: {sl:.2f} (1:1 Risk = {risk_dist:.2f})\n"
                    f"• TP1 (1:2): {tp1_1to2:.2f} | TP2 (1:3): {tp2_1to3:.2f}\n"
                    f"• Confluence ({bear_score}/5): HTF={htf_bias} | Sweep={sweep_type or 'None'} | Struct={structure_event or 'None'}\n"
                    f"• Risk & Streak: {mode_tag}"
                ),
                "priority": "high",
                "tags": "chart_with_downwards_trend,red_circle",
            })

    return alerts


def main() -> None:
    now_utc = datetime.now(timezone.utc)
    active_symbols = get_active_symbols(now_utc)
    state = load_state()
    news_events = check_economic_calendar(now_utc)
    total_alerts = 0

    for symbol in active_symbols:
        try:
            c15 = fetch_candles(symbol, "15min", outputsize=90)
            c60 = fetch_candles(symbol, "1h", outputsize=70)
            if not is_candle_fresh(c15, max_age_seconds=1800):
                print(f"[{symbol}] Skipped stale candle data.")
                continue
            sym_state = state["symbols"].setdefault(symbol, {})
            alerts = analyze_market(symbol, c15, c60, state, sym_state, news_events)
            for alert in alerts:
                send_ntfy(
                    title=alert["title"],
                    body=alert["body"],
                    priority=alert.get("priority", "default"),
                    tags=alert.get("tags", "bell"),
                )
            total_alerts += len(alerts)
        except Exception as e:
            print(f"[{symbol}] Scan error: {e}")

    save_state(state)
    print(f"Scan complete at {now_utc.isoformat()} | Symbols: {active_symbols} | Alerts sent: {total_alerts}")


if __name__ == "__main__":
    main()
