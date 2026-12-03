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
    params = urllib.parse.urlencode({
        "symbol": SYMBOL,
        "interval": INTERVAL,
        "outputsize": LOOKBACK + 5,
        "apikey": api_key,
    })
    url = f"https://api.twelvedata.com/time_series?{params}"
    with urllib.request.urlopen(url, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    if data.get("status") != "ok" or "values" not in data:
        raise RuntimeError(f"Twelve Data error: {data.get('message', data)}")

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
    api_key = os.environ["TWELVE_DATA_KEY"].strip()
    topic = os.environ["NTFY_TOPIC"].strip()

    candles = fetch_candles(api_key)
        if os.getenv("TEST_ALERT", "").lower() == "true":
        test_body = (
            f"Test alert for {SYMBOL} ({INTERVAL})\n"
            f"Latest candle: {candles[-1]['datetime']} | Close: {candles[-1]['close']:.2f}"
        )
        send_ntfy(topic, "XAU/USD Test Notification", test_body)
        print("Sent test alert:", test_body)
        return

    if len(candles) < LOOKBACK + 3:
        print("Not enough candles returned.")
        return

    closed = candles[:-1]
    last_candle = closed[-1]
    entry = last_candle["close"]

    if bull_sweep(closed):
        sl = min(last_candle["low"], closed[-2]["low"])
        risk = max(entry - sl, 0.10)
        tp = entry + (risk * RR_RATIO)
        body = (
            f"BUY {SYMBOL} ({INTERVAL})\n"
            f"Candle: {last_candle['datetime']}\n"
            f"Entry: {entry:.2f}\n"
            f"SL: {sl:.2f} | TP (1:{RR_RATIO}): {tp:.2f}"
        )
        send_ntfy(topic, f"XAU/USD BUY Signal ({INTERVAL})", body)
        print("Sent BUY signal:", body)
    elif bear_sweep(closed):
        sl = max(last_candle["high"], closed[-2]["high"])
        risk = max(sl - entry, 0.10)
        tp = entry - (risk * RR_RATIO)
        body = (
            f"SELL {SYMBOL} ({INTERVAL})\n"
            f"Candle: {last_candle['datetime']}\n"
            f"Entry: {entry:.2f}\n"
            f"SL: {sl:.2f} | TP (1:{RR_RATIO}): {tp:.2f}"
        )
        send_ntfy(topic, f"XAU/USD SELL Signal ({INTERVAL})", body)
        print("Sent SELL signal:", body)
    else:
        print(f"No signal on closed candle {last_candle['datetime']} (close={entry:.2f})")


if __name__ == "__main__":
    main()
