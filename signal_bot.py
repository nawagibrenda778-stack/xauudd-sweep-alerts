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
        send_ntfy(
            topic=topic,
            title=f"{SYMBOL} {INTERVAL} Bullish Sweep",
            message=(
                f"Time: {latest['datetime']} | Close: {latest['close']:.2f} | "
                f"Low: {latest['low']:.2f} | High: {latest['high']:.2f}"
            ),
        )
        print("Sent bullish sweep alert.")
    elif bear_sweep(candles):
        send_ntfy(
            topic=topic,
            title=f"{SYMBOL} {INTERVAL} Bearish Sweep",
            message=(
                f"Time: {latest['datetime']} | Close: {latest['close']:.2f} | "
                f"Low: {latest['low']:.2f} | High: {latest['high']:.2f}"
            ),
        )
        print("Sent bearish sweep alert.")
    else:
        print(
            f"Latest candle: {latest['datetime']} | Close: {latest['close']:.2f} | "
            "No sweep detected."
        )


if __name__ == "__main__":
    main()
