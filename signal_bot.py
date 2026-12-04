import os
import json
from datetime import datetime, timezone
import requests
import numpy as np

# --- CONFIGURATION & SECRETS ---
TD_API_KEY = os.environ.get("TWELVE_DATA_API_KEY", "").strip()
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "").strip()
SYMBOL = os.environ.get("SYMBOL", "XAU/USD").strip()
STATE_FILE = "bot_state.json"

# Risk & Account Parameters
ACCOUNT_BALANCE = float(os.environ.get("ACCOUNT_BALANCE", "100.0"))
BASE_RISK_PCT = float(os.environ.get("BASE_RISK_PCT", "2.0"))
DAILY_DD_LIMIT_PCT = float(os.environ.get("DAILY_DD_LIMIT_PCT", "5.0"))


def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "daily_dd_pct": 0.0,
        "consecutive_losses": 0,
        "last_session": "",
        "last_sweep_key": "",
        "last_structure_key": "",
        "last_zone_key": "",
        "last_signal_key": "",
    }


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
    }
    resp = requests.get(url, params=params, timeout=20)
    resp.raise_for_status()
    data = resp.json()

    if data.get("status") != "ok" or "values" not in data:
        raise RuntimeError(f"Twelve Data API Error ({interval}): {data}")

    candles = []
    for row in reversed(data["values"]):  # Oldest -> Newest
        candles.append({
            "datetime": row["datetime"],
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": float(row.get("volume", 1.0) or 1.0),
        })
    return candles


def get_session_context(now_utc: datetime) -> tuple[str, str]:
    h = now_utc.hour
    if 0 <= h < 7:
        return (
            "ASIAN SESSION",
            "Institutional accumulation & range building; watch liquidity highs/lows.",
        )
    elif 7 <= h < 12:
        return (
            "LONDON SESSION",
            "Institutional manipulation & trend expansion; prime sweep/breakout window.",
        )
    elif 12 <= h < 16:
        return (
            "LONDON/NY OVERLAP",
            "Peak institutional volume & macro news volatility; highest follow-through.",
        )
    elif 16 <= h < 21:
        return (
            "NEW YORK SESSION",
            "US desk continuation or afternoon profit-taking/reversal.",
        )
    return (
        "ROLLOVER / LOW LIQUIDITY",
        "Thin spread window; avoid chasing raw wicks.",
    )


def calc_atr(candles: list[dict], period: int = 14) -> float:
    if len(candles) < period + 1:
        return max(candles[-1]["high"] - candles[-1]["low"], 1.0)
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
    """
    Fixed Range Volume Profile Point of Control (POC):
    delta_p = (RangeHigh - RangeLow) / B
    POC = RangeLow + (b* + 0.5) * delta_p
    """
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
        if all(
            h > candles[i - j]["high"] and h > candles[i + j]["high"]
            for j in range(1, k + 1)
        ):
            swing_highs.append(h)
        if all(
            l < candles[i - j]["low"] and l < candles[i + j]["low"]
            for j in range(1, k + 1)
        ):
            swing_lows.append(l)
    return swing_highs, swing_lows


def detect_active_fvg(candles: list[dict], lookback: int = 10) -> dict | None:
    """
    3-candle FVG detection with invalidation check:
    - Bullish FVG: Low[c3] > High[c1] -> [High[c1], Low[c3]], invalidated if price drops below High[c1].
    - Bearish FVG: High[c3] < Low[c1] -> [High[c3], Low[c1]], invalidated if price spikes above Low[c1].
    """
    curr_low = candles[-1]["low"]
    curr_high = candles[-1]["high"]
    start_idx = max(2, len(candles) - lookback)

    for idx in range(len(candles) - 1, start_idx - 1, -1):
        c1, c3 = candles[idx - 2], candles[idx]
        if c3["low"] > c1["high"]:
            bottom, top = c1["high"], c3["low"]
            if curr_low >= bottom:  # Still valid (not completely blown through)
                return {"type": "BULLISH_FVG", "bottom": bottom, "top": top}
        elif c3["high"] < c1["low"]:
            bottom, top = c3["high"], c1["low"]
            if curr_high <= top:  # Still valid (not completely blown through)
                return {"type": "BEARISH_FVG", "bottom": bottom, "top": top}
    return None


def detect_active_order_block(candles: list[dict], atr: float) -> dict | None:
    """
    Order Block mitigation anchor:
    Last opposing candle before a strong displacement move (>= 1.3 * ATR),
    invalidated if price closes completely past the opposing side.
    """
    curr_close = candles[-1]["close"]
    for idx in range(len(candles) - 2, max(2, len(candles) - 16), -1):
        imp = candles[idx]
        prev = candles[idx - 1]
        body = abs(imp["close"] - imp["open"])
        if body >= 1.3 * atr:
            if imp["close"] > imp["open"] and prev["close"] < prev["open"]:
                if curr_close >= prev["low"]:
                    return {
                        "type": "BULLISH_OB",
                        "low": prev["low"],
                        "high": prev["high"],
                    }
            elif imp["close"] < imp["open"] and prev["close"] > prev["open"]:
                if curr_close <= prev["high"]:
                    return {
                        "type": "BEARISH_OB",
                        "low": prev["low"],
                        "high": prev["high"],
                    }
    return None


def analyze_market(c15: list[dict], c60: list[dict], state: dict) -> list[dict]:
    alerts = []
    now_utc = datetime.now(timezone.utc)
    today_str = now_utc.strftime("%Y-%m-%d")
    if state.get("date") != today_str:
        state["date"] = today_str
        state["daily_dd_pct"] = 0.0
        state["consecutive_losses"] = 0

    curr = c15[-1]
    prev = c15[-2]
    price = curr["close"]
    atr15 = calc_atr(c15, 14)
    tol = 0.25 * atr15

    # 1. Global Sessions & Institutional Participants
    session_name, session_note = get_session_context(now_utc)

    # 2. Multi-Timeframe Top-Down Analysis (1H + 15m)
    closes_60 = [c["close"] for c in c60]
    ema20_60 = calc_ema(closes_60, 20)
    ema50_60 = calc_ema(closes_60, 50)
    htf_bias = (
        "BULLISH"
        if ema20_60 > ema50_60 and closes_60[-1] > ema20_60
        else (
            "BEARISH"
            if ema20_60 < ema50_60 and closes_60[-1] < ema20_60
            else "RANGING"
        )
    )

    # 3. Risk, Capital Preservation, Compounding & Drawdown Back-Up Mode
    backup_mode = (
        state.get("daily_dd_pct", 0.0) >= (DAILY_DD_LIMIT_PCT * 0.6)
        or state.get("consecutive_losses", 0) >= 2
    )
    active_risk_pct = round(BASE_RISK_PCT * 0.5, 2) if backup_mode else BASE_RISK_PCT
    risk_dollars = round(ACCOUNT_BALANCE * (active_risk_pct / 100.0), 2)
    mode_tag = (
        f"DRAW DOWN BACK-UP (A+ Only | Risk Cut to {active_risk_pct}% / ${risk_dollars})"
        if backup_mode
        else f"NORMAL COMPOUNDING (Risk {active_risk_pct}% / ${risk_dollars} | Daily Cap {DAILY_DD_LIMIT_PCT}%)"
    )

    if session_name != state.get("last_session"):
        state["last_session"] = session_name
        alerts.append({
            "title": f"{SYMBOL} | {session_name} Open @ ${price:.2f}",
            "body": (
                f"[{SYMBOL} | SESSION & PARTICIPANT SHIFT]\n"
                f"• Active Window: {session_name} @ ${price:.2f}\n"
                f"• HTF Bias (1H): {htf_bias} (EMA20: ${ema20_60:.2f} | EMA50: ${ema50_60:.2f})\n"
                f"• What to Watch: {session_note}\n"
                f"• Risk Mode: {mode_tag}"
            ),
            "priority": "default",
            "tags": "clock3",
        })

    # 4. Complete AMD Cycle & Liquidity Sweep (8-bar lookback)
    lookback_8 = c15[-9:-1]
    prior_8_high = max(c["high"] for c in lookback_8)
    prior_8_low = min(c["low"] for c in lookback_8)

    sweep_type = None
    sweep_level = None
    if curr["high"] > prior_8_high:
        sweep_type = (
            "BEARISH_MANIPULATION"
            if curr["close"] < prior_8_high
            else "BULLISH_EXPANSION"
        )
        sweep_level = prior_8_high
    elif curr["low"] < prior_8_low:
        sweep_type = (
            "BULLISH_MANIPULATION"
            if curr["close"] > prior_8_low
            else "BEARISH_EXPANSION"
        )
        sweep_level = prior_8_low

    if sweep_type:
        s_key = f"{sweep_type}@{round(sweep_level, 1)}"
        if s_key != state.get("last_sweep_key"):
            state["last_sweep_key"] = s_key
            watch_text = {
                "BEARISH_MANIPULATION": f"Buy-side liquidity swept above ${sweep_level:.2f} & closed back inside. Watch for bearish MSS/FVG to confirm SELL.",
                "BULLISH_MANIPULATION": f"Sell-side liquidity swept below ${sweep_level:.2f} & closed back inside. Watch for bullish MSS/FVG to confirm BUY.",
                "BULLISH_EXPANSION": f"Price broke and closed above ${sweep_level:.2f}. Watch for pullback retest of ${sweep_level:.2f} to confirm true breakout vs. bull trap.",
                "BEARISH_EXPANSION": f"Price broke and closed below ${sweep_level:.2f}. Watch for pullback retest of ${sweep_level:.2f} to confirm breakdown vs. bear trap.",
            }[sweep_type]
            alerts.append({
                "title": f"{SYMBOL}: {sweep_type.replace('_', ' ')} @ ${price:.2f}",
                "body": (
                    f"[{SYMBOL} | {session_name} | AMD & LIQUIDITY]\n"
                    f"• Event Formed: {sweep_type} at ${price:.2f} (Level: ${sweep_level:.2f})\n"
                    f"• HTF Context: {htf_bias}\n"
                    f"• What to Watch: {watch_text}\n"
                    f"• Risk Mode: {mode_tag}"
                ),
                "priority": "default",
                "tags": "rotating_light",
            })

    # 5. Advanced Market Structure Mapping (MSS/BOS) & Supply/Demand Break & Retest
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
    elif (
        any(cl > last_sh for cl in recent_closes)
        and abs(curr["low"] - last_sh) <= tol
        and curr["close"] >= last_sh - tol * 0.5
    ):
        structure_event = "BROKEN_SUPPLY_RETEST"
        structure_level = last_sh
    elif (
        any(cl < last_sl for cl in recent_closes)
        and abs(curr["high"] - last_sl) <= tol
        and curr["close"] <= last_sl + tol * 0.5
    ):
        structure_event = "BROKEN_DEMAND_RETEST"
        structure_level = last_sl

    if structure_event:
        st_key = f"{structure_event}@{round(structure_level, 1)}"
        if st_key != state.get("last_structure_key"):
            state["last_structure_key"] = st_key
            st_watch = {
                "SUPPLY_BROKEN_BULL_MSS": f"Supply at ${structure_level:.2f} broken with candle close. Watch for pullback retest into ${structure_level:.2f} for BUY.",
                "DEMAND_BROKEN_BEAR_MSS": f"Demand at ${structure_level:.2f} broken with candle close. Watch for pullback retest into ${structure_level:.2f} for SELL.",
                "BROKEN_SUPPLY_RETEST": f"Price retesting broken supply (${structure_level:.2f}). Watch for bullish rejection candle to trigger BUY.",
                "BROKEN_DEMAND_RETEST": f"Price retesting broken demand (${structure_level:.2f}). Watch for bearish rejection candle to trigger SELL.",
            }[structure_event]
            alerts.append({
                "title": f"{SYMBOL}: {structure_event.replace('_', ' ')} @ ${price:.2f}",
                "body": (
                    f"[{SYMBOL} | {session_name} | STRUCTURE & S/D]\n"
                    f"• Event Formed: {structure_event} @ ${price:.2f} (Zone: ${structure_level:.2f})\n"
                    f"• HTF Bias: {htf_bias}\n"
                    f"• What to Watch: {st_watch}\n"
                    f"• Risk Mode: {mode_tag}"
                ),
                "priority": "default",
                "tags": "triangular_ruler",
            })

    # 6. FRVP POC, FVG & Institutional Order Block Mitigation
    poc = calc_frvp_poc(c15[-50:], bins=40)
    fvg = detect_active_fvg(c15, lookback=10)
    ob = detect_active_order_block(c15, atr15)

    zone_event = None
    zone_detail = ""
    if fvg and (fvg["bottom"] - tol * 0.3) <= price <= (fvg["top"] + tol * 0.3):
        zone_event = fvg["type"]
        zone_detail = f"{fvg['type']} (${fvg['bottom']:.2f} - ${fvg['top']:.2f})"
    elif ob and (ob["low"] - tol * 0.3) <= price <= (ob["high"] + tol * 0.3):
        zone_event = f"{ob['type']}_MITIGATION"
        zone_detail = f"{ob['type']} (${ob['low']:.2f} - ${ob['high']:.2f})"
    elif abs(price - poc) <= tol * 0.6:
        zone_event = "FRVP_POC_TAP"
        zone_detail = f"FRVP Point of Control (${poc:.2f})"

    if zone_event:
        z_key = f"{zone_event}@{round(price, 1)}"
        if z_key != state.get("last_zone_key"):
            state["last_zone_key"] = z_key
            z_watch = (
                "High-volume FRVP POC magnet—expect two-way liquidity chop; wait for clean break or rejection."
                if zone_event == "FRVP_POC_TAP"
                else "Institutional imbalance/OB zone tapped—watch lower-timeframe rejection candle & MSS for entry."
            )
            alerts.append({
                "title": f"{SYMBOL}: {zone_event.replace('_', ' ')} @ ${price:.2f}",
                "body": (
                    f"[{SYMBOL} | {session_name} | VOLUME & ORDER FLOW]\n"
                    f"• Zone Active: {zone_detail} @ ${price:.2f}\n"
                    f"• FRVP POC: ${poc:.2f} | HTF Bias: {htf_bias}\n"
                    f"• What to Watch: {z_watch}\n"
                    f"• Risk Mode: {mode_tag}"
                ),
                "priority": "default",
                "tags": "bar_chart",
            })

    # 7. High-Probability BUY / SELL Confluence Engine
    bull_score = sum([
        htf_bias == "BULLISH",
        sweep_type in {"BULLISH_MANIPULATION", "BULLISH_EXPANSION"},
        structure_event in {"SUPPLY_BROKEN_BULL_MSS", "BROKEN_SUPPLY_RETEST"},
        zone_event in {"BULLISH_FVG", "BULLISH_OB_MITIGATION"} or price > poc,
        session_name in {"LONDON SESSION", "LONDON/NY OVERLAP", "NEW YORK SESSION"},
    ])

    bear_score = sum([
        htf_bias == "BEARISH",
        sweep_type in {"BEARISH_MANIPULATION", "BEARISH_EXPANSION"},
        structure_event in {"DEMAND_BROKEN_BEAR_MSS", "BROKEN_DEMAND_RETEST"},
        zone_event in {"BEARISH_FVG", "BEARISH_OB_MITIGATION"} or price < poc,
        session_name in {"LONDON SESSION", "LONDON/NY OVERLAP", "NEW YORK SESSION"},
    ])

    required_score = 4 if backup_mode else 3
    sl_dist = max(atr15 * 1.2, 2.0)

    if bull_score >= required_score and bull_score > bear_score:
        sig_key = f"BUY@{round(price, 0)}"
        if sig_key != state.get("last_signal_key"):
            state["last_signal_key"] = sig_key
            sl = price - sl_dist
            tp1 = price + sl_dist * 1.5
            tp2 = price + sl_dist * 2.5
            alerts.append({
                "title": f"HIGH-PROB BUY {SYMBOL} @ ${price:.2f} ({bull_score}/5 Confluence)",
                "body": (
                    f"[{SYMBOL} | {session_name} | HIGH-PROBABILITY BUY]\n"
                    f"• Entry: ~${price:.2f} | SL: ${sl:.2f} | TP1: ${tp1:.2f} | TP2: ${tp2:.2f}\n"
                    f"• Confluence ({bull_score}/5): HTF={htf_bias} | Sweep={sweep_type or 'None'} | Struct={structure_event or 'Trend'} | POC=${poc:.2f}\n"
                    f"• Execution Rule: Wait for 5m/15m bullish candle close confirmation; move SL to BE after TP1.\n"
                    f"• Risk & Capital: {mode_tag}"
                ),
                "priority": "high",
                "tags": "rocket,green_circle",
            })

    elif bear_score >= required_score and bear_score > bull_score:
        sig_key = f"SELL@{round(price, 0)}"
        if sig_key != state.get("last_signal_key"):
            state["last_signal_key"] = sig_key
            sl = price + sl_dist
            tp1 = price - sl_dist * 1.5
            tp2 = price - sl_dist * 2.5
            alerts.append({
                "title": f"HIGH-PROB SELL {SYMBOL} @ ${price:.2f} ({bear_score}/5 Confluence)",
                "body": (
                    f"[{SYMBOL} | {session_name} | HIGH-PROBABILITY SELL]\n"
                    f"• Entry: ~${price:.2f} | SL: ${sl:.2f} | TP1: ${tp1:.2f} | TP2: ${tp2:.2f}\n"
                    f"• Confluence ({bear_score}/5): HTF={htf_bias} | Sweep={sweep_type or 'None'} | Struct={structure_event or 'Trend'} | POC=${poc:.2f}\n"
                    f"• Execution Rule: Wait for 5m/15m bearish candle close confirmation; move SL to BE after TP1.\n"
                    f"• Risk & Capital: {mode_tag}"
                ),
                "priority": "high",
                "tags": "chart_with_downwards_trend,red_circle",
            })

    return alerts


def main() -> None:
    state = load_state()
    c15 = fetch_candles(SYMBOL, "15min", outputsize=90)
    c60 = fetch_candles(SYMBOL, "1h", outputsize=70)

    alerts = analyze_market(c15, c60, state)
    for alert in alerts:
        send_ntfy(
            title=alert["title"],
            body=alert["body"],
            priority=alert.get("priority", "default"),
            tags=alert.get("tags", "bell"),
        )

    save_state(state)
    print(f"Scan complete at {datetime.now(timezone.utc).isoformat()} | Alerts sent: {len(alerts)}")


if __name__ == "__main__":
    main()

