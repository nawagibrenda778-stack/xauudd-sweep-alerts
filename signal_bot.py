import json
import os
import urllib.parse
import urllib.request

SYMBOL = "XAU/USD"
INTERVAL = "15min"
LOOKBACK = 8
RR_RATIO = 1.2
NTFY_SERVER = "https://ntfy.sh"


def fetch_candles(api_key: str) -> list[dict]:
    params = urllib.parse.urlencode(
        {
            "symbol": SYMBOL,
            "interval": INTERVAL,
            "outputsize": LOOKBACK + 5,
            "apikey": api_key,
        }
    )
    url = f"https://api.twelvedata.com/time_series?{params}"
    with urllib.request.urlopen(url, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    if data.get("status") != "ok" or "values" not in data:
        raise RuntimeError(f"Twelve Data error: {data.get('message', data)}")

    candles = []
    for row in reversed(data["values"]):
        candles.append(
            {
                "datetime": row["datetime"],
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
            }
        )
    return candles


def bull_sweep(c: list[dict]) -> bool:
    p, x = c[-2], c[-1]
    prior_low = min(i["low"] for i in c[-(LOOKBACK + 2):-2])
    body = x["close"] - x["open"]
    rng = x["high"] - x["low"]
    return (
        x["low"] < prior_low
        and x["close"] > x["open"]
        and x["close"] > prior_low
        and rng > 0
        and body >= rng * 0.5
        and x["close"] >= max(p["open"], p["close"])
    )


def bear_sweep(c: list[dict]) -> bool:
    p, x = c[-2], c[-1]
    prior_high = max(i["high"] for i in c[-(LOOKBACK + 2):-2])
    body = x["open"] - x["close"]
    rng = x["high"] - x["low"]
    return (
        x["high"] > prior_high
        and x["close"] < x["open"]
        and x["close"] < prior_high
        and rng > 0
        and body >= rng * 0.5
        and x["close"] <= min(p["open"], p["close"])
    )


def build_trade_levels(direction: str, candle: dict, rr_ratio: float) -> dict[str, float] | None:
    entry = candle["close"]
    if direction == "BUY":
        stop_loss = candle["low"]
        risk = entry - stop_loss
        if risk <= 0:
            return None
        take_profit = entry + (risk * rr_ratio)
    elif direction == "SELL":
        stop_loss = candle["high"]
        risk = stop_loss - entry
        if risk <= 0:
            return None
        take_profit = entry - (risk * rr_ratio)
    else:
        return None

    return {
        "entry": entry,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "risk": risk,
    }


def send_ntfy(topic: str, title: str, message: str) -> None:
    url = f"{NTFY_SERVER}/{urllib.parse.quote(topic)}"
    req = urllib.request.Request(
        url,
        data=message.encode("utf-8"),
        headers={
            "Title": title,
            "Priority": "high",
            "Tags": "chart_with_upwards_trend,warning",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        resp.read()


def main() -> None:
    api_key = os.environ["TWELVE_DATA_KEY"]
    topic = os.environ["NTFY_TOPIC"]

    if os.getenv("TEST_ALERT", "").strip().lower() == "true":
        send_ntfy(
            topic=topic,
            title=f"{SYMBOL} {INTERVAL} Test Alert",
            message="Test notification from GitHub Actions workflow.",
        )
        print("Sent test ntfy alert.")
        return

    candles = fetch_candles(api_key)
    if len(candles) < LOOKBACK + 2:
        print("Not enough candles returned yet.")
        return

    latest = candles[-1]
    if bull_sweep(candles):
        levels = build_trade_levels("BUY", latest, RR_RATIO)
        if levels is None:
            print("BUY sweep detected, but invalid risk distance for trade levels.")
            return
        send_ntfy(
            topic=topic,
            title=f"BUY {SYMBOL} ({INTERVAL}) - Bullish Sweep",
            message=(
                f"Signal: BUY {SYMBOL}\n"
                f"Time: {latest['datetime']}\n"
                f"BUY Entry: {levels['entry']:.2f}\n"
                f"SL: {levels['stop_loss']:.2f} (Risk: {levels['risk']:.2f})\n"
                f"TP ({RR_RATIO:.1f}R): {levels['take_profit']:.2f}"
            ),
        )
        print("Sent BUY sweep alert with trade levels.")
    elif bear_sweep(candles):
        levels = build_trade_levels("SELL", latest, RR_RATIO)
        if levels is None:
            print("SELL sweep detected, but invalid risk distance for trade levels.")
            return
        send_ntfy(
            topic=topic,
            title=f"SELL {SYMBOL} ({INTERVAL}) - Bearish Sweep",
            message=(
                f"Signal: SELL {SYMBOL}\n"
                f"Time: {latest['datetime']}\n"
                f"SELL Entry: {levels['entry']:.2f}\n"
                f"SL: {levels['stop_loss']:.2f} (Risk: {levels['risk']:.2f})\n"
                f"TP ({RR_RATIO:.1f}R): {levels['take_profit']:.2f}"
            ),
        )
        print("Sent SELL sweep alert with trade levels.")
    else:
        print(
            f"Latest candle: {latest['datetime']} | Close: {latest['close']:.2f} | "
            "No sweep detected."
        )


if __name__ == "__main__":
    main()
