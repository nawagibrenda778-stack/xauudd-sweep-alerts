import os
import json
import time
from datetime import datetime, timezone
import numpy as np
import requests

API_KEY = os.getenv("TWELVE_DATA_API_KEY", "").strip()
NTFY_TOPIC = os.getenv("NTFY_TOPIC", "").strip()
ACCOUNT_BALANCE = float(os.getenv("ACCOUNT_BALANCE", "100.0"))
BASE_RISK_PCT = float(os.getenv("BASE_RISK_PCT", os.getenv("RISK_PCT", "1.0")))
DAILY_DD_LIMIT_PCT = float(os.getenv("DAILY_DD_LIMIT_PCT", os.getenv("DAILY_DD_CAP_PCT", "3.0")))
MAX_DAILY_TRADES = int(os.getenv("MAX_DAILY_TRADES", "5"))

WEEKDAY_SYMBOLS = [
    s.strip() for s in os.getenv("WEEKDAY_SYMBOLS", "EUR/USD,GBP/USD,XAU/USD").split(",") if s.strip()
]
WEEKEND_SYMBOLS = [
    s.strip() for s in os.getenv("WEEKEND_SYMBOLS", "BTC/USD").split(",") if s.strip()
]

STATE_FILE = "bot_state.json"
COOLDOWN_SECONDS = 3600  # 60 min cooldown per symbol/direction

# Clean-setup & spread-aware guardrails (adjust spread values to match your standard account)
DEFAULT_SPREAD_PTS = {
    "BTC/USD": 25.0,
    "XAU/USD": 0.30,
    "EUR/USD": 0.00015,
    "GBP/USD": 0.00020,
}
MAX_EXTENSION_R = 0.50
MIN_RR_TO_TP1 = 1.20


def get_spread_pts(symbol: str) -> float:
    env_val = os.getenv(f"SPREAD_{symbol.replace('/', '_').upper()}", "").strip()
    if env_val:
        try:
            return max(0.0, float(env_val))
        except ValueError:
            pass
    return DEFAULT_SPREAD_PTS.get(symbol.upper(), 0.0)


def load_state(today_str: str) -> dict:
    default = {
        "date": today_str,
        "daily_trades": 0,
        "daily_dd_pct": 0.0,
        "streak": [],
        "last_alerts": {},
        "active_trades": [],
    }
    if not os.path.exists(STATE_FILE):
        return default
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("date") != today_str:
            default["streak"] = data.get("streak", [])[-5:]
            default["active_trades"] = data.get("active_trades", [])
            return default
        return {**default, **data}
    except Exception:
        return default


def save_state(state: dict) -> None:
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def get_session_name(hour_utc: int) -> str:
    if 0 <= hour_utc < 7:
        return "ASIAN SESSION"
    if 7 <= hour_utc < 12:
        return "LONDON SESSION"
    if 12 <= hour_utc < 17:
        return "LONDON/NY OVERLAP"
    if 17 <= hour_utc < 21:
        return "NEW YORK SESSION"
    return "LATE NY / ROLLOVER"


def fetch_candles(symbol: str, interval: str, outputsize: int = 80) -> list[dict]:
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": API_KEY,
    }
    resp = requests.get(url, params=params, timeout=15)
    data = resp.json()
    if "values" not in data:
        raise RuntimeError(f"TwelveData error for {symbol} ({interval}): {data.get('message', data)}")
    candles = []
    for row in reversed(data["values"]):
        candles.append({
            "datetime": row["datetime"],
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
        })
    return candles


def ema(values: list[float], period: int) -> float:
    arr = np.array(values, dtype=float)
    alpha = 2.0 / (period + 1.0)
    val = arr[0]
    for x in arr[1:]:
        val = alpha * x + (1.0 - alpha) * val
    return float(val)


def calc_atr(candles: list[dict], period: int = 14) -> float:
    trs = []
    for i in range(1, len(candles)):
        h, l, pc = candles[i]["high"], candles[i]["low"], candles[i - 1]["close"]
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    return float(np.mean(trs[-period:])) if trs else 0.0


def detect_fvg(candles: list[dict]) -> tuple[bool, bool]:
    bull_fvg = False
    bear_fvg = False
    for idx in range(len(candles) - 4, len(candles) - 1):
        if idx < 2:
            continue
        c1, c3 = candles[idx - 2], candles[idx]
        if c3["low"] > c1["high"]:
            bull_fvg = True
        if c3["high"] < c1["low"]:
            bear_fvg = True
    return bull_fvg, bear_fvg


def evaluate_clean_entry(
    side: str,
    raw_entry: float,
    raw_sl: float,
    live_price: float,
    atr15: float,
    spread: float,
    r1: float,
    r2: float,
    score: int,
    htf_bias: str,
    has_fvg: bool,
) -> dict:
    min_risk = max(atr15 * 0.8, spread * 2.0, 1e-9)
    if side == "BUY":
        pre_entry = raw_entry - spread
        eff_entry = max(live_price, raw_entry) + spread
        sl = min(raw_sl, eff_entry - min_risk)
        risk_dist = max(eff_entry - sl, min_risk)
        sl = eff_entry - risk_dist
        tp1 = eff_entry + risk_dist * r1
        tp2 = eff_entry + risk_dist * r2
        extension = max(0.0, live_price - raw_entry)
        rr_tp1 = (tp1 - eff_entry) / risk_dist
    else:
        pre_entry = raw_entry + spread
        eff_entry = min(live_price, raw_entry) - spread
        sl = max(raw_sl, eff_entry + min_risk)
        risk_dist = max(sl - eff_entry, min_risk)
        sl = eff_entry + risk_dist
        tp1 = eff_entry - risk_dist * r1
        tp2 = eff_entry - risk_dist * r2
        extension = max(0.0, raw_entry - live_price)
        rr_tp1 = (eff_entry - tp1) / risk_dist

    max_ext = MAX_EXTENSION_R * risk_dist
    reason = "READY"
    actionable = True

    if extension > max_ext:
        actionable = False
        reason = "Extended past entry — wait for pullback"
    elif score < 5 and htf_bias == "RANGING" and not has_fvg:
        actionable = False
        reason = "4/5 RANGING without FVG — watch only"
    elif rr_tp1 < MIN_RR_TO_TP1:
        actionable = False
        reason = f"R:R {rr_tp1:.2f} below {MIN_RR_TO_TP1:.2f} after spread"

    return {
        "actionable": actionable,
        "reason": reason,
        "pre_entry": pre_entry,
        "eff_entry": eff_entry,
        "sl": sl,
        "tp1": tp1,
        "tp2": tp2,
        "risk_dist": risk_dist,
        "spread": spread,
    }


def send_ntfy(title: str, body: str, priority: str = "high", tags: str = "chart_with_upwards_trend") -> None:
    if not NTFY_TOPIC:
        print(f"[DRY RUN] {title}\n{body}\n")
        return
    url = f"https://ntfy.sh/{NTFY_TOPIC}"
    headers = {
        "Title": title.encode("utf-8"),
        "Priority": priority,
        "Tags": tags,
    }
    requests.post(url, data=body.encode("utf-8"), headers=headers, timeout=15)


def fmt_price(symbol: str, val: float) -> str:
    return f"{val:.2f}" if ("XAU" in symbol or "BTC" in symbol) else f"{val:.5f}"


def check_active_trades(symbol: str, recent_candles: list[dict], state: dict, session: str) -> int:
    remaining = []
    closed_alerts = 0
    streak_str = "".join(state["streak"][-5:]) if state["streak"] else "NONE"

    for trade in state.get("active_trades", []):
        if trade["symbol"] != symbol:
            remaining.append(trade)
            continue

        side = trade["side"]
        sl = trade["sl"]
        tp1 = trade["tp1"]
        tp2 = trade["tp2"]
        hi = max(c["high"] for c in recent_candles)
        lo = min(c["low"] for c in recent_candles)

        outcome = None
        exit_price = None

        if side == "BUY":
            if lo <= sl:
                outcome = "SL_HIT"
                exit_price = sl
            elif hi >= tp2:
                outcome = "TP2_HIT"
                exit_price = tp2
            elif hi >= tp1:
                outcome = "TP1_HIT"
                exit_price = tp1
        else:
            if hi >= sl:
                outcome = "SL_HIT"
                exit_price = sl
            elif lo <= tp2:
                outcome = "TP2_HIT"
                exit_price = tp2
            elif lo <= tp1:
                outcome = "TP1_HIT"
                exit_price = tp1

        if outcome is None:
            remaining.append(trade)
            continue

        state["last_alerts"].pop(f"{symbol}_{side}", None)

        if outcome == "SL_HIT":
            state["streak"].append("L")
            state["daily_dd_pct"] = round(state.get("daily_dd_pct", 0.0) + BASE_RISK_PCT, 2)
            streak_str = "".join(state["streak"][-5:])
            title = f"🛑 STOP LOSS HIT | {symbol} {side} @ {fmt_price(symbol, exit_price)}"
            body = (
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"📌 {symbol}  |  {session}\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"• Entry : {fmt_price(symbol, trade['entry'])}\n"
                f"• Exit  : {fmt_price(symbol, exit_price)} (-1.0R)\n"
                f"• Day DD: {state['daily_dd_pct']}% / {DAILY_DD_LIMIT_PCT}% cap\n"
                f"• Streak: {streak_str}\n"
                f"• Status: Cooldown cleared — scanning fresh setups"
            )
            send_ntfy(title, body, priority="high", tags="octagonal_sign,chart_with_downwards_trend")
        else:
            state["streak"].append("W")
            streak_str = "".join(state["streak"][-5:])
            rr_label = f"1:{trade['r2']}" if outcome == "TP2_HIT" else f"1:{trade['r1']}"
            title = f"🎯 {outcome.replace('_', ' ')} | {symbol} {side} @ {fmt_price(symbol, exit_price)}"
            body = (
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"📌 {symbol}  |  {session}\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"• Entry : {fmt_price(symbol, trade['entry'])}\n"
                f"• Exit  : {fmt_price(symbol, exit_price)} (+{rr_label})\n"
                f"• Day DD: {state['daily_dd_pct']}% / {DAILY_DD_LIMIT_PCT}% cap\n"
                f"• Streak: {streak_str}\n"
                f"• Status: Cooldown cleared — ready for next setup"
            )
            send_ntfy(title, body, priority="urgent", tags="dart,white_check_mark")

        state["streak"] = state["streak"][-5:]
        closed_alerts += 1

    state["active_trades"] = remaining
    return closed_alerts


def analyze_symbol(symbol: str, now_utc: datetime, is_weekend: bool, state: dict) -> int:
    c15 = fetch_candles(symbol, "15min", 80)
    c60 = fetch_candles(symbol, "1h", 80)

    session = get_session_name(now_utc.hour)
    alerts_sent = check_active_trades(symbol, c15[-4:], state, session)

    closed = c15[-2]
    prev = c15[-3]
    live_price = c15[-1]["close"]
    atr15 = calc_atr(c15[:-1], 14)
    spread = get_spread_pts(symbol)

    closes60 = [c["close"] for c in c60[:-1]]
    ema20_60 = ema(closes60[-40:], 20)
    ema50_60 = ema(closes60[-60:], 50)
    if closes60[-1] > ema20_60 > ema50_60:
        htf_bias = "BULLISH"
    elif closes60[-1] < ema20_60 < ema50_60:
        htf_bias = "BEARISH"
    else:
        htf_bias = "RANGING"

    lookback = c15[-22:-2]
    swing_high = max(c["high"] for c in lookback)
    swing_low = min(c["low"] for c in lookback)

    h1_low = min(c["low"] for c in c60[-24:-1])
    h1_high = max(c["high"] for c in c60[-24:-1])
    sup_low, sup_high = min(h1_low, swing_low), min(h1_low, swing_low) + atr15 * 1.2
    res_low, res_high = max(h1_high, swing_high) - atr15 * 1.2, max(h1_high, swing_high)

    bull_sweep = closed["low"] < swing_low and closed["close"] > swing_low
    bear_sweep = closed["high"] > swing_high and closed["close"] < swing_high
    bull_break = closed["close"] > swing_high and prev["close"] <= swing_high
    bear_break = closed["close"] < swing_low and prev["close"] >= swing_low
    bull_retest = prev["close"] > swing_high and closed["low"] <= swing_high + atr15 * 0.35 and closed["close"] > closed["open"]
    bear_retest = prev["close"] < swing_low and closed["high"] >= swing_low - atr15 * 0.35 and closed["close"] < closed["open"]

    bull_fvg, bear_fvg = detect_fvg(c15[:-1])
    in_killzone = session in ("LONDON SESSION", "LONDON/NY OVERLAP", "NEW YORK SESSION")

    bull_score = 0
    sweep_tag = "NONE"
    struct_tag = "NONE"

    if bull_sweep:
        bull_score += 1
        sweep_tag = "LIQUIDITY_SWEEP"
    elif closed["close"] > closed["open"] and (closed["close"] - closed["open"]) > atr15 * 0.6:
        bull_score += 1
        sweep_tag = "BULLISH_EXPANSION"

    if bull_break:
        bull_score += 1
        struct_tag = "SUPPLY_BROKEN_BULL_MSS"
    elif bull_retest:
        bull_score += 1
        struct_tag = "BROKEN_SUPPLY_RETEST"

    if bull_fvg:
        bull_score += 1
    if htf_bias == "BULLISH" or (htf_bias == "RANGING" and closed["close"] > ema(closes60[-20:], 20)):
        bull_score += 1
    if in_killzone or is_weekend:
        bull_score += 1

    bear_score = 0
    bear_sweep_tag = "NONE"
    bear_struct_tag = "NONE"

    if bear_sweep:
        bear_score += 1
        bear_sweep_tag = "LIQUIDITY_SWEEP"
    elif closed["close"] < closed["open"] and (closed["open"] - closed["close"]) > atr15 * 0.6:
        bear_score += 1
        bear_sweep_tag = "BEARISH_EXPANSION"

    if bear_break:
        bear_score += 1
        bear_struct_tag = "DEMAND_BROKEN_BEAR_MSS"
    elif bear_retest:
        bear_score += 1
        bear_struct_tag = "BROKEN_DEMAND_RETEST"

    if bear_fvg:
        bear_score += 1
    if htf_bias == "BEARISH" or (htf_bias == "RANGING" and closed["close"] < ema(closes60[-20:], 20)):
        bear_score += 1
    if in_killzone or is_weekend:
        bear_score += 1

    now_ts = int(now_utc.timestamp())
    streak_str = "".join(state["streak"][-5:]) if state["streak"] else "NONE"
    risk_usd = round(ACCOUNT_BALANCE * (BASE_RISK_PCT / 100.0), 2)
    r1, r2 = (1.5, 2.2) if (is_weekend or htf_bias == "RANGING") else (2.0, 3.0)

    if bull_score >= 4 and struct_tag != "NONE" and closed["close"] > closed["open"]:
        raw_entry = closed["close"]
        raw_sl = min(closed["low"], prev["low"]) - atr15 * 0.6
        ev = evaluate_clean_entry(
            side="BUY",
            raw_entry=raw_entry,
            raw_sl=raw_sl,
            live_price=live_price,
            atr15=atr15,
            spread=spread,
            r1=r1,
            r2=r2,
            score=bull_score,
            htf_bias=htf_bias,
            has_fvg=bull_fvg,
        )

        if ev["actionable"]:
            key = f"{symbol}_BUY"
            if now_ts - state["last_alerts"].get(key, 0) >= COOLDOWN_SECONDS:
                entry = ev["eff_entry"]
                sl = ev["sl"]
                tp1 = ev["tp1"]
                tp2 = ev["tp2"]
                risk_dist = ev["risk_dist"]

                state["daily_trades"] += 1
                state["last_alerts"][key] = now_ts
                state["active_trades"].append({
                    "symbol": symbol,
                    "side": "BUY",
                    "entry": entry,
                    "sl": sl,
                    "tp1": tp1,
                    "tp2": tp2,
                    "r1": r1,
                    "r2": r2,
                })

                title = f"🟢 BUY {symbol} @ {fmt_price(symbol, entry)} ({bull_score}/5)"
                body = (
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"📌 {symbol}  |  {session}\n"
                    f"🕒 15M Close : {closed['datetime']} (Live: {fmt_price(symbol, live_price)})\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"🎯 Entry : {fmt_price(symbol, entry)} (Pre: {fmt_price(symbol, ev['pre_entry'])}, Spd: {fmt_price(symbol, spread)})\n"
                    f"🛑 SL    : {fmt_price(symbol, sl)}  (1R = {fmt_price(symbol, risk_dist)})\n"
                    f"✅ TP1   : {fmt_price(symbol, tp1)}  (1:{r1})\n"
                    f"🚀 TP2   : {fmt_price(symbol, tp2)}  (1:{r2})\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"🧠 Confluence ({bull_score}/5):\n"
                    f"• HTF Bias : {htf_bias}\n"
                    f"• Sweep    : {sweep_tag}\n"
                    f"• Structure: {struct_tag}\n"
                    f"• FVG      : {'YES' if bull_fvg else 'NO'}\n"
                    f"• Support  : {fmt_price(symbol, sup_low)} - {fmt_price(symbol, sup_high)}\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"🛡️ Risk: {BASE_RISK_PCT}% (${risk_usd}) | Cap: {DAILY_DD_LIMIT_PCT}% | Trades: {state['daily_trades']}/{MAX_DAILY_TRADES} | Streak: {streak_str}"
                )
                send_ntfy(title, body, priority="urgent", tags="green_circle,rocket")
                alerts_sent += 1
        else:
            key = f"{symbol}_WATCH_BUY"
            if now_ts - state["last_alerts"].get(key, 0) >= COOLDOWN_SECONDS:
                state["last_alerts"][key] = now_ts
                title = f"👀 WATCH BUY {symbol} ({bull_score}/5) | Pre: {fmt_price(symbol, ev['pre_entry'])}"
                body = (
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"📌 {symbol}  |  {session}\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"• Live Price : {fmt_price(symbol, live_price)}\n"
                    f"• Pre-Entry  : {fmt_price(symbol, ev['pre_entry'])} | Eff: {fmt_price(symbol, ev['eff_entry'])}\n"
                    f"• Guard Note : {ev['reason']}\n"
                    f"• HTF Bias   : {htf_bias} | FVG: {'YES' if bull_fvg else 'NO'}\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"🛡️ Risk: {BASE_RISK_PCT}% (${risk_usd}) | Cap: {DAILY_DD_LIMIT_PCT}% | Trades: {state['daily_trades']}/{MAX_DAILY_TRADES}"
                )
                send_ntfy(title, body, priority="default", tags="eyes,hourglass_flowing_sand")
                alerts_sent += 1

    elif bear_score >= 4 and bear_struct_tag != "NONE" and closed["close"] < closed["open"]:
        raw_entry = closed["close"]
        raw_sl = max(closed["high"], prev["high"]) + atr15 * 0.6
        ev = evaluate_clean_entry(
            side="SELL",
            raw_entry=raw_entry,
            raw_sl=raw_sl,
            live_price=live_price,
            atr15=atr15,
            spread=spread,
            r1=r1,
            r2=r2,
            score=bear_score,
            htf_bias=htf_bias,
            has_fvg=bear_fvg,
        )

        if ev["actionable"]:
            key = f"{symbol}_SELL"
            if now_ts - state["last_alerts"].get(key, 0) >= COOLDOWN_SECONDS:
                entry = ev["eff_entry"]
                sl = ev["sl"]
                tp1 = ev["tp1"]
                tp2 = ev["tp2"]
                risk_dist = ev["risk_dist"]

                state["daily_trades"] += 1
                state["last_alerts"][key] = now_ts
                state["active_trades"].append({
                    "symbol": symbol,
                    "side": "SELL",
                    "entry": entry,
                    "sl": sl,
                    "tp1": tp1,
                    "tp2": tp2,
                    "r1": r1,
                    "r2": r2,
                })

                title = f"🔴 SELL {symbol} @ {fmt_price(symbol, entry)} ({bear_score}/5)"
                body = (
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"📌 {symbol}  |  {session}\n"
                    f"🕒 15M Close : {closed['datetime']} (Live: {fmt_price(symbol, live_price)})\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"🎯 Entry : {fmt_price(symbol, entry)} (Pre: {fmt_price(symbol, ev['pre_entry'])}, Spd: {fmt_price(symbol, spread)})\n"
                    f"🛑 SL    : {fmt_price(symbol, sl)}  (1R = {fmt_price(symbol, risk_dist)})\n"
                    f"✅ TP1   : {fmt_price(symbol, tp1)}  (1:{r1})\n"
                    f"🚀 TP2   : {fmt_price(symbol, tp2)}  (1:{r2})\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"🧠 Confluence ({bear_score}/5):\n"
                    f"• HTF Bias : {htf_bias}\n"
                    f"• Sweep    : {bear_sweep_tag}\n"
                    f"• Structure: {bear_struct_tag}\n"
                    f"• FVG      : {'YES' if bear_fvg else 'NO'}\n"
                    f"• Resist.  : {fmt_price(symbol, res_low)} - {fmt_price(symbol, res_high)}\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"🛡️ Risk: {BASE_RISK_PCT}% (${risk_usd}) | Cap: {DAILY_DD_LIMIT_PCT}% | Trades: {state['daily_trades']}/{MAX_DAILY_TRADES} | Streak: {streak_str}"
                )
                send_ntfy(title, body, priority="urgent", tags="red_circle,chart_with_downwards_trend")
                alerts_sent += 1
        else:
            key = f"{symbol}_WATCH_SELL"
            if now_ts - state["last_alerts"].get(key, 0) >= COOLDOWN_SECONDS:
                state["last_alerts"][key] = now_ts
                title = f"👀 WATCH SELL {symbol} ({bear_score}/5) | Pre: {fmt_price(symbol, ev['pre_entry'])}"
                body = (
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"📌 {symbol}  |  {session}\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"• Live Price : {fmt_price(symbol, live_price)}\n"
                    f"• Pre-Entry  : {fmt_price(symbol, ev['pre_entry'])} | Eff: {fmt_price(symbol, ev['eff_entry'])}\n"
                    f"• Guard Note : {ev['reason']}\n"
                    f"• HTF Bias   : {htf_bias} | FVG: {'YES' if bear_fvg else 'NO'}\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"🛡️ Risk: {BASE_RISK_PCT}% (${risk_usd}) | Cap: {DAILY_DD_LIMIT_PCT}% | Trades: {state['daily_trades']}/{MAX_DAILY_TRADES}"
                )
                send_ntfy(title, body, priority="default", tags="eyes,hourglass_flowing_sand")
                alerts_sent += 1

    else:
        near_sup = abs(live_price - sup_high) <= atr15 * 0.6 or (sup_low <= live_price <= sup_high)
        near_res = abs(live_price - res_low) <= atr15 * 0.6 or (res_low <= live_price <= res_high)
        if near_sup or near_res:
            zone_type = "SUPPORT" if near_sup else "RESISTANCE"
            z_low, z_high = (sup_low, sup_high) if near_sup else (res_low, res_high)
            key = f"{symbol}_ZONE_{zone_type}"
            if now_ts - state["last_alerts"].get(key, 0) >= COOLDOWN_SECONDS * 2:
                state["last_alerts"][key] = now_ts
                title = f"📍 {symbol} AT {zone_type} ({fmt_price(symbol, z_low)} - {fmt_price(symbol, z_high)})"
                body = (
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"📌 {symbol}  |  {session}\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"• Live Price: {fmt_price(symbol, live_price)}\n"
                    f"• HTF Bias  : {htf_bias}\n"
                    f"• Action    : Wait for 15m sweep & closed candle confirmation\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"🛡️ Risk: {BASE_RISK_PCT}% (${risk_usd}) | Cap: {DAILY_DD_LIMIT_PCT}% | Trades: {state['daily_trades']}/{MAX_DAILY_TRADES}"
                )
                send_ntfy(title, body, priority="default", tags="triangular_flag_on_post")
                alerts_sent += 1

    return alerts_sent


def main() -> None:
    now_utc = datetime.now(timezone.utc)
    today_str = now_utc.strftime("%Y-%m-%d")
    state = load_state(today_str)

    if state["daily_dd_pct"] >= DAILY_DD_LIMIT_PCT:
        print(f"Daily drawdown cap reached ({state['daily_dd_pct']}%). Halting scans.")
        save_state(state)
        return
    if state["daily_trades"] >= MAX_DAILY_TRADES:
        print(f"Max daily trades reached ({state['daily_trades']}/{MAX_DAILY_TRADES}). Halting scans.")
        save_state(state)
        return

    is_weekend = now_utc.weekday() >= 5
    symbols = WEEKEND_SYMBOLS if is_weekend else WEEKDAY_SYMBOLS
    total_alerts = 0

    for idx, sym in enumerate(symbols):
        if state["daily_trades"] >= MAX_DAILY_TRADES:
            break
        try:
            total_alerts += analyze_symbol(sym, now_utc, is_weekend, state)
        except Exception as exc:
            print(f"Error analyzing {sym}: {exc}")
        if idx < len(symbols) - 1:
            time.sleep(16)

    save_state(state)
    print(f"Scan complete at {now_utc.isoformat()} | Symbols: {symbols} | Alerts sent: {total_alerts} | Trades today: {state['daily_trades']}/{MAX_DAILY_TRADES}")


if __name__ == "__main__":
    main()
