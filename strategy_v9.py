"""V9 paper-only decision rules. No IO, no order execution, no live keys."""
import math
import numpy as np
import pandas as pd

LABEL = "V9 Trend + Fibonacci + Volume"
TARGET_CLOSED = 100
MAX_POSITIONS = 15
REWARD_RATIO = 4
ENTRY_VOLUME = 1.5
VOLUME_MODES = {
    "ALL_ON": "Tüm hacim filtreleri açık",
    "DAILY_OFF": "Günlük hacim kapalı; 4H hacim açık",
    "ALL_OFF": "Tüm hacim filtreleri kapalı",
}
def normalize_volume_mode(mode):
    return mode if mode in VOLUME_MODES else "ALL_ON"

def disabled_volume_checks(mode):
    mode = normalize_volume_mode(mode)
    return {"D_VOL","PULLBACK_VOL","ENTRY_VOL"} if mode == "ALL_OFF" else {"D_VOL"} if mode == "DAILY_OFF" else set()

def bypass_volume_checks(diag, mode):
    # Preserve observed measurements, but disabled rules cannot block a signal.
    diag["disabled_checks"] = {k: diag["checks"].pop(k) for k in disabled_volume_checks(mode) if k in diag["checks"]}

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


# Stable identifiers used by the diagnostic dashboard; they do not alter rules.
FILTER_LABELS = {
    "D_VOL":"Günlük hacim ≥ 1x",
    "EMA":"EMA50/EMA200 ve fiyat yönü",
    "D_STRUCT":"Günlük tepe/dip yapısı + yön uyumu",
    "ATR":"4H ATR geçerliliği",
    "SWING":"4H teyitli swing ve yaş aralığı",
    "IMPULSE":"İmpuls büyüklüğü ≥ 2 ATR",
    "ANCHOR":"İmpuls seviyeleri korunuyor",
    "FIB":"4H Fibonacci 0,500–0,618 teması",
    "REVERSAL":"4H dönüş mumu teyidi",
    "PULLBACK_VOL":"Düzeltme hacmi < impuls hacmi",
    "ENTRY_VOL":"4H giriş hacmi ≥ 1,5x",
    "PRICE":"Giriş fiyatı sapması ≤ 0,25 ATR",
    "RISK":"Pozisyon/stop/marjin uygunluğu",
}
SIGNAL_HISTORY_LIMIT = 1500


def _finite(value):
    x = float(value)
    return x if math.isfinite(x) else None


def daily_direction_diagnosed(d, volume_mode="ALL_ON"):
    """Original daily decision, with independent diagnostics from the same bars."""
    diag = {"checks": {}, "disabled_checks": {}, "metrics": {}, "first_blocker": ""}
    checks, metrics = diag["checks"], diag["metrics"]
    if len(d) < 210:
        return 0, 0.0, diag
    close = d.close
    e50 = close.ewm(span=50, adjust=False).mean().iloc[-1]
    e200 = close.ewm(span=200, adjust=False).mean().iloc[-1]
    vol = float(d.qv.iloc[-1] / d.qv.iloc[-21:-1].mean())
    checks["D_VOL"] = bool(math.isfinite(vol) and vol >= 1)
    ema_direction = 1 if close.iloc[-1] > e50 > e200 else -1 if close.iloc[-1] < e50 < e200 else 0
    checks["EMA"] = bool(ema_direction)
    metrics.update({"daily_volume":_finite(vol), "ema50":_finite(e50), "ema200":_finite(e200),
                    "daily_close":_finite(close.iloc[-1]), "ema_direction":ema_direction})
    recent = d.tail(90).reset_index(drop=True)
    hi = pivots(recent, "high", True)
    lo = pivots(recent, "low", False)
    structure_direction = 0
    if min(len(hi), len(lo)) >= 2:
        hh = recent.high.iloc[hi[-1]] > recent.high.iloc[hi[-2]]
        hl = recent.low.iloc[lo[-1]] > recent.low.iloc[lo[-2]]
        lh = recent.high.iloc[hi[-1]] < recent.high.iloc[hi[-2]]
        ll = recent.low.iloc[lo[-1]] < recent.low.iloc[lo[-2]]
        structure_direction = 1 if hh and hl else -1 if lh and ll else 0
    metrics.update({"structure_direction":structure_direction,"pivot_highs":len(hi),"pivot_lows":len(lo)})
    checks["D_STRUCT"] = bool(structure_direction and (not ema_direction or structure_direction == ema_direction))
    # Same original outcome; the additional checks when volume fails are observational.
    order = ("D_VOL","EMA","D_STRUCT")
    bypass_volume_checks(diag, volume_mode)
    diag["first_blocker"] = next((k for k in order if k in checks and not checks[k]), "")
    direction = ema_direction if not diag["first_blocker"] else 0
    return direction, vol, diag


def daily_direction(d, volume_mode="ALL_ON"):
    direction, volume, _ = daily_direction_diagnosed(d, volume_mode)
    return direction, volume


def entry_signal_diagnosed(d, direction, volume_mode="ALL_ON"):
    """Original entry decision with explicit pass/fail results and measured values."""
    diag = {"checks": {}, "disabled_checks": {}, "metrics": {}, "first_blocker": ""}
    checks, metrics = diag["checks"], diag["metrics"]
    def reject(check):
        checks[check] = False
        diag["first_blocker"] = check
        return None, diag
    if direction not in (-1, 1) or len(d) < 40:
        return None, diag
    d = d.tail(100).reset_index(drop=True)
    previous = d.close.shift()
    tr = pd.concat([d.high-d.low, (d.high-previous).abs(), (d.low-previous).abs()], axis=1).max(axis=1)
    atr = float(tr.ewm(alpha=1/14, adjust=False).mean().iloc[-1])
    metrics["atr"] = _finite(atr)
    if not math.isfinite(atr) or atr <= 0:
        return reject("ATR")
    checks["ATR"] = True
    history = d.iloc[:-1]
    if direction == 1:
        ends = pivots(history, "high", True)
        starts = pivots(history, "low", False)
    else:
        ends = pivots(history, "low", False)
        starts = pivots(history, "high", True)
    if not ends:
        return reject("SWING")
    b = ends[-1]
    eligible = [i for i in starts if i < b]
    metrics["swing_age_bars"] = len(d)-1-b
    if not eligible or not 3 <= len(d)-1-b <= 20:
        return reject("SWING")
    a = eligible[-1]
    metrics["impulse_bars"] = b-a
    if b-a < 2 or b-a > 50:
        return reject("SWING")
    checks["SWING"] = True
    origin = float(d.low.iloc[a] if direction == 1 else d.high.iloc[a])
    end = float(d.high.iloc[b] if direction == 1 else d.low.iloc[b])
    span = direction * (end-origin)
    metrics["impulse_atr"] = _finite(span/atr)
    if span < 2*atr:
        return reject("IMPULSE")
    checks["IMPULSE"] = True
    zone_low, zone_high = sorted((end-direction*.5*span, end-direction*.618*span))
    correction = d.iloc[b+1:-1]
    last = d.iloc[-1]
    metrics.update({"fib_low":_finite(zone_low),"fib_high":_finite(zone_high),
                    "signal_close":_finite(last.close),
                    "signal_extreme":_finite(last.low if direction==1 else last.high)})
    after = d.iloc[b+1:]
    if direction == 1:
        anchor_valid = not (after.high.max() > end or after.low.min() <= origin)
        reversal = last.close > last.open and last.close > d.close.iloc[-2] and last.close >= (last.high+last.low)/2
        touch = zone_low <= last.low <= zone_high and last.close >= zone_low
    else:
        anchor_valid = not (after.low.min() < end or after.high.max() >= origin)
        reversal = last.close < last.open and last.close < d.close.iloc[-2] and last.close <= (last.high+last.low)/2
        touch = zone_low <= last.high <= zone_high and last.close <= zone_high
    checks["ANCHOR"] = bool(anchor_valid)
    # Still compute independent checks for diagnostics when the anchor is invalid.
    checks["REVERSAL"] = bool(reversal)
    checks["FIB"] = bool(touch)
    impulse_vol = float(d.qv.iloc[a:b+1].mean())
    correction_vol = float(correction.qv.mean())
    base_vol = float(d.qv.iloc[-21:-1].mean())
    ratio = float(last.qv / base_vol)
    checks["PULLBACK_VOL"] = bool(0 < correction_vol < impulse_vol)
    # Original rejection is ratio < 1.5; validated volume inputs are positive/finite.
    checks["ENTRY_VOL"] = bool(not ratio < ENTRY_VOLUME)
    metrics["entry_volume"] = _finite(ratio)
    metrics["pullback_volume"] = _finite(correction_vol/impulse_vol) if impulse_vol else None
    order = ("ANCHOR","REVERSAL","FIB","PULLBACK_VOL","ENTRY_VOL")
    bypass_volume_checks(diag, volume_mode)
    diag["first_blocker"] = next((k for k in order if k in checks and not checks[k]), "")
    if diag["first_blocker"]:
        return None, diag
    return {"direction": direction, "atr": atr, "signal_close": float(last.close),
            "zone_low": zone_low, "zone_high": zone_high, "entry_volume_ratio": ratio,
            "correction_volume_ratio": correction_vol/impulse_vol,
            "anchor_start": str(d.date.iloc[a]), "anchor_end": str(d.date.iloc[b]),
            "bar": str(last.date)}, diag


def entry_signal(d, direction, volume_mode="ALL_ON"):
    return entry_signal_diagnosed(d, direction, volume_mode)[0]


def cohort_counts(state):
    closed = sum(t.get("Strateji") == LABEL for t in state.get("trades", []))
    opened = sum(p.get("strategy") == LABEL for p in state.get("positions", []))
    return closed, opened


def may_open(state):
    closed, opened = cohort_counts(state)
    return closed + opened < TARGET_CLOSED and len(state.get("positions", [])) < MAX_POSITIONS
