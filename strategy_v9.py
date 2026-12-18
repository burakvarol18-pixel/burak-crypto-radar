"""V9 paper-only decision rules. No IO, no order execution, no live keys."""
import math
import numpy as np
import pandas as pd

LABEL = "V9 Trend + Fibonacci + Volume"
TARGET_CLOSED = 100
MAX_POSITIONS = 15
REWARD_RATIO = 4
ENTRY_VOLUME = 1.5
# OKX instruments metadata classifies the base asset; unknown categories fail closed.
# https://www.okx.com/docs-v5/en/ (GET /api/v5/public/instruments, instCategory)
def is_crypto_swap(inst, category):
    parts = inst.split("-")
    return len(parts) == 3 and parts[1:] == ["USDT", "SWAP"] and str(category) == "1"


def closed_bars_diagnosed(data, interval, now):
    """Same closed-bar acceptance rules, with an explicit rejection reason."""
    d = data.loc[data["confirm"].astype(str).eq("1")].sort_values("date").copy()
    d = d.drop_duplicates("date", keep=False).reset_index(drop=True)
    count = len(d)
    info = {"received_closed": count, "valid_closed": 0, "reason_code": "", "reason": ""}
    def reject(code, reason):
        return d.iloc[0:0], {**info, "reason_code": code, "reason": reason}
    if d.empty:
        return reject("NO_CLOSED", "Kapanmış ve benzersiz mum bulunamadı.")
    cols = ["open", "high", "low", "close", "qv"]
    d[cols] = d[cols].apply(pd.to_numeric, errors="coerce")
    price_cols = ["open", "high", "low", "close"]
    price_valid = (
        np.isfinite(d[price_cols]).all(axis=1)
        & (d[price_cols] > 0).all(axis=1)
        & (d.high >= d[["open", "close", "low"]].max(axis=1))
        & (d.low <= d[["open", "close", "high"]].min(axis=1))
    )
    volume_valid = np.isfinite(d.qv) & (d.qv > 0)
    bad_price, bad_volume = int((~price_valid).sum()), int((~volume_valid).sum())
    if bad_price or bad_volume:
        if bad_price and bad_volume:
            return reject("INVALID_PRICE_VOLUME", f"{bad_price} geçersiz fiyat mumu, {bad_volume} geçersiz hacim mumu.")
        if bad_price:
            return reject("INVALID_OHLC", f"{bad_price} mumda fiyat/OHLC geçersiz.")
        return reject("INVALID_VOLUME", f"{bad_volume} mumda hacim eksik, sıfır veya geçersiz.")
    delta = pd.Timedelta(interval)
    now = pd.Timestamp(now)
    expected = now.floor(interval) - delta
    if d.date.iloc[-1] != expected:
        return reject("STALE_CANDLE", f"Son kapanmış mum güncel değil: {d.date.iloc[-1]}; beklenen {expected}.")
    gaps = int((~d.date.diff().iloc[1:].eq(delta)).sum())
    if gaps:
        return reject("CANDLE_GAP", f"Mum serisinde {gaps} zaman aralığı boşluğu var.")
    return d, {**info, "valid_closed": len(d)}


def closed_bars(data, interval, now):
    """Only complete, current, contiguous, valid OHLC and quote-volume candles."""
    return closed_bars_diagnosed(data, interval, now)[0]


def pivots(d, col, high, width=2):
    """A pivot requires two completed neighboring candles on each side."""
    a = d[col].to_numpy()
    out = []
    for i in range(width, len(a) - width):
        others = np.r_[a[i-width:i], a[i+1:i+width+1]]
        if (a[i] > others.max()) if high else (a[i] < others.min()):
            out.append(i)
    return out


def daily_direction(d):
    if len(d) < 210:
        return 0, 0.0
    close = d.close
    e50 = close.ewm(span=50, adjust=False).mean().iloc[-1]
    e200 = close.ewm(span=200, adjust=False).mean().iloc[-1]
    vol = float(d.qv.iloc[-1] / d.qv.iloc[-21:-1].mean())
    if not math.isfinite(vol) or vol < 1:
        return 0, vol
    recent = d.tail(90).reset_index(drop=True)
    hi = pivots(recent, "high", True)
    lo = pivots(recent, "low", False)
    if min(len(hi), len(lo)) < 2:
        return 0, vol
    hh = recent.high.iloc[hi[-1]] > recent.high.iloc[hi[-2]]
    hl = recent.low.iloc[lo[-1]] > recent.low.iloc[lo[-2]]
    lh = recent.high.iloc[hi[-1]] < recent.high.iloc[hi[-2]]
    ll = recent.low.iloc[lo[-1]] < recent.low.iloc[lo[-2]]
    if close.iloc[-1] > e50 > e200 and hh and hl:
        return 1, vol
    if close.iloc[-1] < e50 < e200 and lh and ll:
        return -1, vol
    return 0, vol


def entry_signal(d, direction):
    """Return a signal only after the retracement candle closes.
    Anchor pivots use data *before* the entry candle, with 2-bar confirmation.
    """
    if direction not in (-1, 1) or len(d) < 40:
        return None
    d = d.tail(100).reset_index(drop=True)
    previous = d.close.shift()
    tr = pd.concat([d.high-d.low, (d.high-previous).abs(), (d.low-previous).abs()], axis=1).max(axis=1)
    atr = float(tr.ewm(alpha=1/14, adjust=False).mean().iloc[-1])
    if not math.isfinite(atr) or atr <= 0:
        return None
    history = d.iloc[:-1]
    if direction == 1:
        ends = pivots(history, "high", True)
        starts = pivots(history, "low", False)
    else:
        ends = pivots(history, "low", False)
        starts = pivots(history, "high", True)
    if not ends:
        return None
    b = ends[-1]
    eligible = [i for i in starts if i < b]
    if not eligible or not 3 <= len(d)-1-b <= 20:
        return None
    a = eligible[-1]
    if b-a < 2 or b-a > 50:
        return None
    origin = float(d.low.iloc[a] if direction == 1 else d.high.iloc[a])
    end = float(d.high.iloc[b] if direction == 1 else d.low.iloc[b])
    span = direction * (end-origin)
    if span < 2*atr:
        return None
    zone_low, zone_high = sorted((end-direction*.5*span, end-direction*.618*span))
    correction = d.iloc[b+1:-1]
    last = d.iloc[-1]
    # No new extreme or invalidation of impulse origin after anchor.
    after = d.iloc[b+1:]
    if direction == 1:
        if after.high.max() > end or after.low.min() <= origin:
            return None
        reversal = last.close > last.open and last.close > d.close.iloc[-2] and last.close >= (last.high+last.low)/2
        touch = zone_low <= last.low <= zone_high and last.close >= zone_low
    else:
        if after.low.min() < end or after.high.max() >= origin:
            return None
        reversal = last.close < last.open and last.close < d.close.iloc[-2] and last.close <= (last.high+last.low)/2
        touch = zone_low <= last.high <= zone_high and last.close <= zone_high
    # Volume contraction during pullback vs impulse; latest candle not in either baseline.
    impulse_vol = float(d.qv.iloc[a:b+1].mean())
    correction_vol = float(correction.qv.mean())
    base_vol = float(d.qv.iloc[-21:-1].mean())
    ratio = float(last.qv / base_vol)
    if not reversal or not touch or not (0 < correction_vol < impulse_vol) or ratio < ENTRY_VOLUME:
        return None
    return {"direction": direction, "atr": atr, "signal_close": float(last.close),
            "zone_low": zone_low, "zone_high": zone_high, "entry_volume_ratio": ratio,
            "correction_volume_ratio": correction_vol/impulse_vol,
            "anchor_start": str(d.date.iloc[a]), "anchor_end": str(d.date.iloc[b]),
            "bar": str(last.date)}


def cohort_counts(state):
    closed = sum(t.get("Strateji") == LABEL for t in state.get("trades", []))
    opened = sum(p.get("strategy") == LABEL for p in state.get("positions", []))
    return closed, opened


def may_open(state):
    closed, opened = cohort_counts(state)
    return closed + opened < TARGET_CLOSED and len(state.get("positions", [])) < MAX_POSITIONS
