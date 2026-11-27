import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ==========================================
# KONFIGURATION
# ==========================================
TICKER = "NQ=F"  # Nasdaq 100 E-Mini Futures (sehr nah am US100 CFD)
DISCORD_WEBHOOK_URL = "https://discord.com/api/webhooks/1504904438832169030/jAGcI28nEQ3HKzQi0oc4FbmTp-H6yf-A_YRL7SdnEKa1hXUJn7L5rix4PH_nmWkdp1fS"

# Deine Gewinner-Parameter aus V21
EMA_FAST = 9
EMA_SLOW = 21
RSI_PERIOD = 14
RSI_MAX_LONG = 65
RSI_MIN_SHORT = 35
STRUCTURE_LOOKBACK = 12
SAFETY_PUFFER = 5.0
MIN_SL_POINTS = 20.0
MAX_SL_POINTS = 65.0
TARGET_CRV = 3.5
TRAILING_START_CRV = 2.0
START_HOUR_UTC = 14
END_HOUR_UTC = 18


def send_discord_alert(message):
    if "DEINE_DISCORD" in DISCORD_WEBHOOK_URL:
        print(f"[DISCORD SIMULATION]: {message}")
        return
    data = {"content": message}
    try:
        requests.post(DISCORD_WEBHOOK_URL, json=data, timeout=5)
    except Exception as e:
        print(f"Fehler beim Senden an Discord: {e}")


def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def fetch_and_prepare_data(period="60d"):
    # Lade M5 und M30 Daten
    df_m5 = yf.download(
        TICKER, period=period, interval="5m", progress=False, multi_level_index=False
    )
    df_m30 = yf.download(
        TICKER, period=period, interval="30m", progress=False, multi_level_index=False
    )

    if df_m5.empty or df_m30.empty:
        return pd.DataFrame()

    # Zeitzone sicherstellen (UTC)
    df_m5.index = df_m5.index.tz_convert("UTC")
    df_m30.index = df_m30.index.tz_convert("UTC")

    # M30 Indikatoren (Trend)
    df_m30["EMA_Fast_30"] = (
        df_m30["Close"].ewm(span=EMA_FAST, adjust=False).mean()
    )
    df_m30["EMA_Slow_30"] = (
        df_m30["Close"].ewm(span=EMA_SLOW, adjust=False).mean()
    )
    # Shift um 1, damit im Live- und Backtest-Modus nur abgeschlossene M30 Kerzen genutzt werden!
    df_m30["Trend_Long"] = (
        df_m30["EMA_Fast_30"].shift(1) > df_m30["EMA_Slow_30"].shift(1)
    )
    df_m30["Trend_Short"] = (
        df_m30["EMA_Fast_30"].shift(1) < df_m30["EMA_Slow_30"].shift(1)
    )

    # M5 Indikatoren (Einstieg)
    df_m5["EMA_Fast"] = df_m5["Close"].ewm(span=EMA_FAST, adjust=False).mean()
    df_m5["EMA_Slow"] = df_m5["Close"].ewm(span=EMA_SLOW, adjust=False).mean()
    df_m5["RSI"] = calculate_rsi(df_m5["Close"], RSI_PERIOD)

    # M30 Trend sauber auf M5 mappen (Forward Fill)
    df = df_m5.join(df_m30[["Trend_Long", "Trend_Short"]], how="left")
    df[["Trend_Long", "Trend_Short"]] = df[
        ["Trend_Long", "Trend_Short"]
    ].ffill()
    return df.dropna()
def run_backtest(df, ema_f, ema_s, crv, start_h, end_h):
    df = df.copy()
    df["EMA_Fast"] = df["Close"].ewm(span=ema_f, adjust=False).mean()
    df["EMA_Slow"] = df["Close"].ewm(span=ema_s, adjust=False).mean()

    in_position = False
    pos_type = None
    entry_price = 0.0
    sl_price = 0.0
    tp_price = 0.0
    initial_risk = 0.0

    wins, losses, total_points = 0, 0, 0.0

    for i in range(STRUCTURE_LOOKBACK + 2, len(df)):
        row = df.iloc[i]
        prev1 = df.iloc[i - 1]
        prev2 = df.iloc[i - 2]
        hour = row.name.hour

        # 1. Zeitfilter & Auto-Close
        if hour >= end_h or hour < start_h:
            if in_position:
                pnl = (
                    (row["Open"] - entry_price)
                    if pos_type == "LONG"
                    else (entry_price - row["Open"])
                )
                total_points += pnl
                if pnl > 0:
                    wins += 1
                else:
                    losses += 1
                in_position = False
            continue

        # 2. Positions-Management (SL, TP & Kerzen-Trailing)
        if in_position:
            if pos_type == "LONG":
                if row["Low"] <= sl_price:
                    pnl = sl_price - entry_price
                    total_points += pnl
                    if pnl > 0:
                        wins += 1
                    else:
                        losses += 1
                    in_position = False
                    continue
                elif row["High"] >= tp_price:
                    pnl = tp_price - entry_price
                    total_points += pnl
                    wins += 1
                    in_position = False
                    continue

                # Trailing ab CRV
                if (row["High"] - entry_price) >= (
                    initial_risk * TRAILING_START_CRV
                ):
                    if prev1["Low"] > sl_price and prev1["Low"] < row["Close"]:
                        sl_price = prev1["Low"]

            elif pos_type == "SHORT":
                if row["High"] >= sl_price:
                    pnl = entry_price - sl_price
                    total_points += pnl
                    if pnl > 0:
                        wins += 1
                    else:
                        losses += 1
                    in_position = False
                    continue
                elif row["Low"] <= tp_price:
                    pnl = entry_price - tp_price
                    total_points += pnl
                    wins += 1
                    in_position = False
                    continue

                # Trailing ab CRV
                if (entry_price - row["Low"]) >= (
                    initial_risk * TRAILING_START_CRV
                ):
                    if prev1["High"] < sl_price and prev1["High"] > row["Close"]:
                        sl_price = prev1["High"]

        # 3. Einstiegssignale prüfen (auf Basis abgeschlossener Kerze prev1)
        if not in_position:
            long_sig = (
                (prev1["EMA_Fast"] > prev1["EMA_Slow"])
                and (prev2["EMA_Fast"] <= prev2["EMA_Slow"])
                and prev1["Trend_Long"]
                and (prev1["RSI"] < RSI_MAX_LONG)
            )
            short_sig = (
                (prev1["EMA_Fast"] < prev1["EMA_Slow"])
                and (prev2["EMA_Fast"] >= prev2["EMA_Slow"])
                and prev1["Trend_Short"]
                and (prev1["RSI"] > RSI_MIN_SHORT)
            )

            if long_sig:
                lowest_low = (
                    df["Low"].iloc[i - STRUCTURE_LOOKBACK : i].min()
                )
                sl_dist = max(
                    MIN_SL_POINTS,
                    min(
                        MAX_SL_POINTS,
                        (row["Open"] - lowest_low) + SAFETY_PUFFER,
                    ),
                )
                entry_price = row["Open"]
                sl_price = entry_price - sl_dist
                tp_price = entry_price + (sl_dist * crv)
                initial_risk = sl_dist
                pos_type = "LONG"
                in_position = True

            elif short_sig:
                highest_high = (
                    df["High"].iloc[i - STRUCTURE_LOOKBACK : i].max()
                )
                sl_dist = max(
                    MIN_SL_POINTS,
                    min(
                        MAX_SL_POINTS,
                        (highest_high - row["Open"]) + SAFETY_PUFFER,
                    ),
                )
                entry_price = row["Open"]
                sl_price = entry_price + sl_dist
                tp_price = entry_price - (sl_dist * crv)
                initial_risk = sl_dist
                pos_type = "SHORT"
                in_position = True

    return wins, losses, round(total_points, 2)


def run_optimizer():
    print("Lade historische Daten für Backtest-Optimierung (letzte 60 Tage)...")
    df = fetch_and_prepare_data(period="60d")
    if df.empty:
        print("Fehler beim Laden der Daten.")
        return

    # Konfigurationen, die automatisch durchgetestet werden
    configs = [
        {"ema_f": 9, "ema_s": 21, "crv": 2.5, "start": 7, "end": 18},
        {"ema_f": 9, "ema_s": 21, "crv": 3.5, "start": 7, "end": 18},
        {"ema_f": 14, "ema_s": 50, "crv": 3.0, "start": 7, "end": 18},
        {"ema_f": 9, "ema_s": 21, "crv": 3.5, "start": 14, "end": 18},
    ]

    print("\n--- ERGEBNISSE DER AUTOMATISCHEN OPTIMIERUNG (IN INDEX-PUNKTEN) ---")
    for c in configs:
        w, l, pts = run_backtest(
            df, c["ema_f"], c["ema_s"], c["crv"], c["start"], c["end"]
        )
        print(
            f"EMA {c['ema_f']}/{c['ema_s']} | CRV {c['crv']} | Zeit {c['start']}-{c['end']} UTC -> "
            f"Punkte: {pts} | Gewinner: {w} / Verlierer: {l}"
        )


def run_live_discord_scanner():
    print(f"\nStarte Live-Scanner für {TICKER}. Warte auf M5 Kerzenschluss...")
    last_checked_bar = None

    while True:
        try:
            now_utc = datetime.now(timezone.utc)
            if START_HOUR_UTC <= now_utc.hour < END_HOUR_UTC:
                df = fetch_and_prepare_data(period="5d")
                if not df.empty:
                    # prev1 ist die gerade frisch geschlossene 5-Minuten-Kerze
                    prev1 = df.iloc[-2]
                    prev2 = df.iloc[-3]
                    current_open = df.iloc[-1]["Open"]
                    bar_time = prev1.name

                    if last_checked_bar != bar_time:
                        last_checked_bar = bar_time

                        long_sig = (
                            (prev1["EMA_Fast"] > prev1["EMA_Slow"])
                            and (prev2["EMA_Fast"] <= prev2["EMA_Slow"])
                            and prev1["Trend_Long"]
                            and (prev1["RSI"] < RSI_MAX_LONG)
                        )
                        short_sig = (
                            (prev1["EMA_Fast"] < prev1["EMA_Slow"])
                            and (prev2["EMA_Fast"] >= prev2["EMA_Slow"])
                            and prev1["Trend_Short"]
                            and (prev1["RSI"] > RSI_MIN_SHORT)
                        )

                        if long_sig:
                            lowest_low = (
                                df["Low"].iloc[-STRUCTURE_LOOKBACK - 1 : -1].min()
                            )
                            sl_dist = max(
                                MIN_SL_POINTS,
                                min(
                                    MAX_SL_POINTS,
                                    (current_open - lowest_low) + SAFETY_PUFFER,
                                ),
                            )
                            sl = round(current_open - sl_dist, 2)
                            tp = round(
                                current_open + (sl_dist * TARGET_CRV), 2
                            )
                            msg = (
                                f"🟢 **NASDAQ LONG SIGNAL** ({bar_time.strftime('%H:%M')} UTC)\n"
                                f"Einstieg: ~{current_open:.2f} | SL: {sl} (-{sl_dist:.1f} Pkt) | TP: {tp}"
                            )
                            send_discord_alert(msg)

                        elif short_sig:
                            highest_high = (
                                df["High"].iloc[-STRUCTURE_LOOKBACK - 1 : -1].max()
                            )
                            sl_dist = max(
                                MIN_SL_POINTS,
                                min(
                                    MAX_SL_POINTS,
                                    (highest_high - current_open) + SAFETY_PUFFER,
                                ),
                            )
                            sl = round(current_open + sl_dist, 2)
                            tp = round(
                                current_open - (sl_dist * TARGET_CRV), 2
                            )
                            msg = (
                                f"🔴 **NASDAQ SHORT SIGNAL** ({bar_time.strftime('%H:%M')} UTC)\n"
                                f"Einstieg: ~{current_open:.2f} | SL: {sl} (+{sl_dist:.1f} Pkt) | TP: {tp}"
                            )
                            send_discord_alert(msg)

            time.sleep(20)  # Prüft alle 20 Sekunden auf eine neue Kerze
        except Exception as e:
            print(f"Fehler im Live-Loop: {e}")
            time.sleep(30)


if __name__ == "__main__":
    # 1. Zuerst läuft der automatische Vergleich verschiedener Einstellungen
    run_optimizer()

    # 2. Danach wechselt das Skript nahtlos in den Live-Discord-Modus
    run_live_discord_scanner()
