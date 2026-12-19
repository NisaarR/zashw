"""
EMA 20/50 pullback bot - 5m - 1:3 RR - "smooth bend" filter
Trades on Binance Futures DEMO (fake money). Sends alerts to Telegram.

Run:  python ema_demo_bot.py
Keys go in a .env file (see .env.example). Never commit .env to GitHub.
"""
import os
import sys
import time
import traceback

import ccxt
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

# ----------------------------- SETTINGS -----------------------------
SYMBOLS = ["BTC/USDT:USDT", "ETH/USDT:USDT", "XAU/USDT:USDT"]  # missing ones are skipped
TIMEFRAME = "5m"
EMA_FAST, EMA_SLOW = 20, 50
RR = 3.0                      # 1:3 risk-reward
RISK_PCT = 0.01               # risk 1% of balance per trade
LEVERAGE = 10                 # cap on position size
ATR_LEN = 14
SL_LOOKBACK = 3               # SL beyond the lowest low / highest high of last N candles
SL_ATR_BUFFER = 0.2           # extra buffer = 0.2 * ATR
MAX_RISK_PCT_OF_PRICE = 0.02  # skip setups with stop wider than 2% of price

# "Smooth bend" filter: both EMAs must slope the same way for N bars with steady curvature
SMOOTH_BARS = 6
MAX_CURVATURE = 0.5           # lower = stricter (0.5 means slope may not jump more than ~50% bar to bar)

MODE = os.getenv("BINANCE_MODE", "demo")   # demo | testnet | live(not supported on purpose)
POLL_SECONDS = 10
# --------------------------------------------------------------------


def make_exchange():
    ex = ccxt.binanceusdm({
        "apiKey": os.getenv("BINANCE_KEY"),
        "secret": os.getenv("BINANCE_SECRET"),
        "enableRateLimit": True,
        "options": {"defaultType": "future"},
    })
    if MODE == "demo":
        ex.enable_demo_trading(True)      # demo.binance.com keys
    elif MODE == "testnet":
        ex.set_sandbox_mode(True)         # testnet.binancefuture.com keys
    else:
        raise SystemExit("This bot only runs on demo/testnet. Set BINANCE_MODE=demo or testnet.")
    ex.load_markets()
    return ex


def notify(text):
    print(text)
    token, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return
    try:
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      json={"chat_id": chat, "text": text}, timeout=10)
    except Exception as e:
        print("telegram error:", e)


def get_candles(ex, sym):
    raw = ex.fetch_ohlcv(sym, TIMEFRAME, limit=250)
    df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "vol"])
    df = df.iloc[:-1].reset_index(drop=True)          # drop the still-forming candle (no repainting)
    df["ema_f"] = df["close"].ewm(span=EMA_FAST, adjust=False).mean()
    df["ema_s"] = df["close"].ewm(span=EMA_SLOW, adjust=False).mean()
    tr = pd.concat([df["high"] - df["low"],
                    (df["high"] - df["close"].shift()).abs(),
                    (df["low"] - df["close"].shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(span=ATR_LEN, adjust=False).mean()
    return df


def smooth_bend(df, side):
    """side: +1 long, -1 short. True if both EMAs curve steadily in the trade direction."""
    a = df["ema_f"].diff().iloc[-SMOOTH_BARS:]
    b = df["ema_s"].diff().iloc[-SMOOTH_BARS:]
    if side == 1 and not ((a > 0).all() and (b > 0).all()):
        return False
    if side == -1 and not ((a < 0).all() and (b < 0).all()):
        return False
    curvature = a.diff().abs().iloc[1:].mean()
    return curvature <= MAX_CURVATURE * a.abs().mean()


def find_signal(df):
    c = df.iloc[-1]
    recent = df.iloc[-SL_LOOKBACK:]
    # LONG: uptrend, price pulled back to the fast EMA and closed back above it on a green candle
    if c.ema_f > c.ema_s and c.low <= c.ema_f < c.close and c.close > c.open and smooth_bend(df, 1):
        entry = c.close
        sl = recent["low"].min() - SL_ATR_BUFFER * c.atr
        return "buy", entry, sl, entry + RR * (entry - sl)
    # SHORT: mirror image
    if c.ema_f < c.ema_s and c.high >= c.ema_f > c.close and c.close < c.open and smooth_bend(df, -1):
        entry = c.close
        sl = recent["high"].max() + SL_ATR_BUFFER * c.atr
        return "sell", entry, sl, entry - RR * (sl - entry)
    return None


def has_position(ex, sym):
    for p in ex.fetch_positions([sym]):
        if abs(float(p.get("contracts") or 0)) > 0:
            return True
    return False


def place_trade(ex, sym, side, entry, sl, tp):
    risk = abs(entry - sl)
    if risk <= 0 or risk / entry > MAX_RISK_PCT_OF_PRICE:
        print(f"{sym}: stop too wide/narrow, skipped")
        return
    balance = float(ex.fetch_balance()["USDT"]["free"])
    qty = balance * RISK_PCT / risk
    qty = min(qty, balance * LEVERAGE * 0.95 / entry)           # leverage cap
    qty = float(ex.amount_to_precision(sym, qty))
    min_amt = (ex.market(sym)["limits"]["amount"]["min"] or 0)
    if qty < min_amt or qty <= 0:
        print(f"{sym}: size {qty} below minimum {min_amt}, skipped")
        return

    ex.set_leverage(LEVERAGE, sym)
    opp = "sell" if side == "buy" else "buy"
    sl_p, tp_p = ex.price_to_precision(sym, sl), ex.price_to_precision(sym, tp)

    ex.create_order(sym, "market", side, qty)
    ex.create_order(sym, "STOP_MARKET", opp, qty, None, {"stopPrice": sl_p, "reduceOnly": True})
    ex.create_order(sym, "TAKE_PROFIT_MARKET", opp, qty, None, {"stopPrice": tp_p, "reduceOnly": True})

    notify(f"{'LONG' if side == 'buy' else 'SHORT'} {sym} [{TIMEFRAME}] (DEMO)\n"
           f"Entry ~{entry:.4f}\nSL {sl_p}\nTP {tp_p}  (1:{RR:g})\nSize {qty}")


def cleanup_orders(ex, sym):
    """If the position closed (SL or TP hit), cancel the leftover other leg."""
    try:
        ex.cancel_all_orders(sym)
    except Exception as e:
        print("cleanup:", e)


MAX_SIGNAL_AGE_SEC = 600   # GitHub cron can run late; ignore signals older than this


def scan(ex, sym, last_ts, once):
    df = get_candles(ex, sym)
    ts = int(df["ts"].iloc[-1])
    if last_ts.get(sym) == ts:
        return                                    # already handled this candle
    last_ts[sym] = ts
    if once:
        candle_close_ms = ts + 5 * 60 * 1000
        if time.time() * 1000 - candle_close_ms > MAX_SIGNAL_AGE_SEC * 1000:
            print(f"{sym}: latest candle too old, skipped")
            return
    if has_position(ex, sym):
        return                                    # one trade at a time
    cleanup_orders(ex, sym)
    sig = find_signal(df)
    if sig:
        place_trade(ex, sym, *sig)
    else:
        print(f"{sym}: no setup")


def main():
    once = "--once" in sys.argv or os.getenv("RUN_ONCE") == "1"   # --once = single pass (GitHub Actions)
    ex = make_exchange()
    symbols = [s for s in SYMBOLS if s in ex.markets]
    if not once:
        skipped = set(SYMBOLS) - set(symbols)
        notify(f"EMA {EMA_FAST}/{EMA_SLOW} demo bot started on {MODE}. Symbols: {', '.join(symbols)}"
               + (f" (not available: {', '.join(skipped)})" if skipped else ""))
    last_ts = {}
    while True:
        for sym in symbols:
            try:
                scan(ex, sym, last_ts, once)
            except Exception:
                traceback.print_exc()
        if once:
            break
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
