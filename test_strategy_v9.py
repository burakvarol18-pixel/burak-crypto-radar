"""Offline regression tests. No network and no credentials."""
import unittest
from datetime import datetime, timezone
from unittest.mock import patch
import os
import sys
import types
import pandas as pd
import numpy as np
import strategy_v9 as v9


def bars(prices, freq, now, volumes=None):
    p = np.array(prices, dtype=float)
    return pd.DataFrame({"date": pd.date_range(end=pd.Timestamp(now).floor(freq)-pd.Timedelta(freq.replace("D","d")),
                                     periods=len(p),freq=freq), "open":p-.3,"high":p+1,"low":p-1,
                         "close":p,"qv":volumes if volumes is not None else np.full(len(p),100.),"confirm":"1"})


def daily(now):
    i=np.arange(250)
    d=bars(100+i*.35+4*np.sin(i*2*np.pi/12),"1D",now)
    d.loc[d.index[-1],"qv"]=120.
    return d


def fib(now):
    p=list(100+np.sin(np.arange(60)*.8)*2)+[97,93,90,93,98,105,112,119,120,116,111,104,106]
    d=bars(p,"4h",now,[100.]*(len(p)-5)+[100,50,50,50,220])
    d.loc[d.index[-1],"low"]=103
    d.loc[d.index[-1],"open"]=104
    return d


def mirror(d, pivot=300):
    d=d.copy()
    high=d.high.copy()
    d.high=pivot-d.low
    d.low=pivot-high
    d.open=pivot-d.open
    d.close=pivot-d.close
    return d


class Rules(unittest.TestCase):
    def setUp(self):
        self.now=datetime.now(timezone.utc)

    def test_daily_both_directions(self):
        d=daily(self.now)
        self.assertEqual(v9.daily_direction(d)[0],1)
        self.assertEqual(v9.daily_direction(mirror(d))[0],-1)
        d.loc[d.index[-1],"qv"]=50
        self.assertEqual(v9.daily_direction(d)[0],0)

    def test_confirmed_fib_both_directions(self):
        d=fib(self.now)
        for direction,frame in ((1,d),(-1,mirror(d))):
            r=v9.entry_signal(frame,direction)
            self.assertIsNotNone(r)
            self.assertEqual(r["direction"],direction)
            self.assertGreaterEqual(r["entry_volume_ratio"],1.5)
            self.assertLess(r["correction_volume_ratio"],1)

    def test_reject_missing_volume_or_reversal(self):
        d=fib(self.now)
        d.loc[d.index[-1],"qv"]=50
        self.assertIsNone(v9.entry_signal(d,1))
        d=fib(self.now)
        d.loc[d.index[-4:-2],"qv"]=500
        self.assertIsNone(v9.entry_signal(d,1))
        d=fib(self.now)
        d.loc[d.index[-1],"open"]=107
        self.assertIsNone(v9.entry_signal(d,1))
        d=fib(self.now)
        d.loc[d.index[-1],"low"]=99
        self.assertIsNone(v9.entry_signal(d,1))

    def test_volume_modes_preserve_nonvolume_rules(self):
        d=daily(self.now)
        d.loc[d.index[-1],"qv"]=50.
        for direction,frame in ((1,d),(-1,mirror(d))):
            for mode in ("DAILY_OFF","ALL_OFF"):
                actual,_,diag=v9.daily_direction_diagnosed(frame,mode)
                self.assertEqual(actual,direction)
                self.assertEqual(diag["disabled_checks"],{"D_VOL":False})
                self.assertNotIn("D_VOL",diag["checks"])
            self.assertEqual(v9.daily_direction(frame,"unknown")[0],0)
        d=fib(self.now)
        d.loc[d.index[-4:-2],"qv"]=500.
        d.loc[d.index[-1],"qv"]=10.
        for direction,frame in ((1,d),(-1,mirror(d))):
            self.assertIsNone(v9.entry_signal(frame,direction,"DAILY_OFF"))
            result,diag=v9.entry_signal_diagnosed(frame,direction,"ALL_OFF")
            self.assertIsNotNone(result)
            self.assertEqual(diag["disabled_checks"],{"PULLBACK_VOL":False,"ENTRY_VOL":False})
        d.loc[d.index[-1],"open"]=107.
        self.assertIsNone(v9.entry_signal(d,1,"ALL_OFF"))
        self.assertTrue(v9.closed_bars(d.assign(qv=0),"4h",self.now).empty)

    def test_relaxed_mode_rescan_and_no_duplicate_closed_trade(self):
        os.environ.setdefault("SUPABASE_URL","https://example.invalid")
        os.environ.setdefault("SUPABASE_SECRET_KEY","offline-test")
        import worker
        c={"enabled":True,"strategy":v9.LABEL,"scan_count":60,"max_positions":15,"reward_ratio":4}
        q="BTC-USDT-SWAP"
        state={"cash":1786.06,"trades":[{"Strateji":"old"}]*240,"positions":[],"seen":[]}
        universe=[{"id":q,"px":106,"vol":1000,"category":"1"}]
        d=daily(self.now)
        d.loc[d.index[-1],"qv"]=50.
        d4=fib(self.now)
        d4.loc[d4.index[-4:-2],"qv"]=500.
        d4.loc[d4.index[-1],"qv"]=10.
        with patch.object(worker,"candles",side_effect=lambda q,bar:d if bar=="1Dutc" else d4), \
             patch.object(worker,"okx",return_value=[{"last":"106"}]),patch.object(worker,"save"), \
             patch.object(worker,"config_status"),patch.object(worker,"config",return_value=c):
            worker.scan_v9(state,c,universe,{},self.now)
            self.assertEqual(len(state["positions"]),0)
            c["v9_volume_mode"]="ALL_OFF"
            worker.scan_v9(state,c,universe,{},self.now)
            self.assertEqual(len(state["positions"]),1)
            self.assertEqual(state["positions"][0]["v9_evidence"]["V9 Hacim Modu"],"ALL_OFF")
            record=state["v9_signal_analysis"]["latest"][q]
            self.assertEqual(record["status"],"OPENED")
            self.assertEqual(record["volume_mode"],"ALL_OFF")
            self.assertEqual(len(record["disabled_checks"]),3)
            self.assertEqual(len(state["v9_signal_analysis"]["samples"]),2)
            worker.close(state,state["positions"][0],106,"MANUEL")
            self.assertEqual(len(state["trades"]),241)
            c["v9_volume_mode"]="DAILY_OFF"
            worker.scan_v9(state,c,universe,{},self.now)
            self.assertEqual(len(state["positions"]),0)
            self.assertEqual(len(state["trades"]),241)
            self.assertEqual(state["v9_data_health"]["pairs"][q]["scan_status"],"SKIPPED")

    def test_completed_only_and_freshness(self):
        d=fib(self.now)
        extra=d.iloc[[-1]].copy()
        extra["date"]+=pd.Timedelta(hours=4)
        extra["confirm"]="0"
        result=v9.closed_bars(pd.concat([d,extra]),"4h",self.now)
        self.assertEqual(len(result),len(d))
        self.assertTrue(v9.closed_bars(d.iloc[:-1],"4h",self.now).empty)
        self.assertTrue(v9.closed_bars(d.drop(d.index[4]),"4h",self.now).empty)

    def test_signal_diagnostics_independent_failures(self):
        d=daily(self.now)
        direction,_,diag=v9.daily_direction_diagnosed(d)
        self.assertEqual(direction,1)
        self.assertTrue(all(diag["checks"].values()))
        d.loc[d.index[-1],"qv"]=50.
        direction,_,diag=v9.daily_direction_diagnosed(d)
        self.assertEqual(direction,0)
        self.assertEqual(diag["first_blocker"],"D_VOL")
        self.assertFalse(diag["checks"]["D_VOL"])
        self.assertTrue(diag["checks"]["EMA"])
        self.assertTrue(diag["checks"]["D_STRUCT"])
        d=fib(self.now)
        d.loc[d.index[-1],"qv"]=50.
        d.loc[d.index[-1],"open"]=107.
        result,diag=v9.entry_signal_diagnosed(d,1)
        self.assertIsNone(result)
        self.assertFalse(diag["checks"]["ENTRY_VOL"])
        self.assertFalse(diag["checks"]["REVERSAL"])
        self.assertTrue(diag["checks"]["FIB"])
        self.assertEqual(diag["first_blocker"],"REVERSAL")
        for direction,frame in ((1,fib(self.now)),(-1,mirror(fib(self.now)))):
            result,diag=v9.entry_signal_diagnosed(frame,direction)
            self.assertIsNotNone(result)
            self.assertTrue(all(diag["checks"].values()))
            self.assertEqual(diag["first_blocker"],"")

    def test_signal_replay_does_not_open_or_duplicate(self):
        if "requests" not in sys.modules:
            try:
                import requests
            except ImportError:
                sys.modules["requests"]=types.SimpleNamespace(RequestException=RuntimeError)
        os.environ.setdefault("SUPABASE_URL","https://example.invalid")
        os.environ.setdefault("SUPABASE_SECRET_KEY","offline-test")
        import worker
        q="BTC-USDT-SWAP"
        key=f"V9|{q}|{pd.Timestamp(self.now).floor('4h')-pd.Timedelta(hours=4)}"
        cfg={"enabled":True,"strategy":v9.LABEL,"max_positions":15,"scan_count":60}
        state={"cash":1786.06,"trades":[{"Strateji":"old"}]*240,"positions":[],"seen":[key]}
        universe=[{"id":q,"px":106,"vol":1000,"category":"1"}]
        with patch.object(worker,"candles",side_effect=lambda q,bar:daily(self.now) if bar=="1Dutc" else fib(self.now)) as candles, \
             patch.object(worker,"okx") as okx,patch.object(worker,"save"),patch.object(worker,"config_status"),patch.object(worker,"config") as config:
            worker.scan_v9(state,cfg,universe,{},self.now)
            record=state["v9_signal_analysis"]["latest"][q]
            self.assertEqual(record["status"],"SIGNAL_REPLAY")
            self.assertTrue(record["replay"])
            self.assertEqual(state["cash"],1786.06)
            self.assertEqual(state["positions"],[])
            self.assertEqual(state["seen"],[key])
            self.assertEqual(len(state["trades"]),240)
            self.assertEqual(len(state["v9_signal_analysis"]["samples"]),1)
            self.assertEqual(candles.call_count,2)
            worker.scan_v9(state,cfg,universe,{},self.now)
            self.assertEqual(len(state["v9_signal_analysis"]["samples"]),1)
            self.assertEqual(candles.call_count,2)
            okx.assert_not_called()
            config.assert_not_called()

    def test_data_health_rejection_codes_and_same_policy(self):
        d=daily(self.now)
        valid,info=v9.closed_bars_diagnosed(d,"1D",self.now)
        self.assertEqual(len(valid),250)
        self.assertEqual(info["valid_closed"],250)
        self.assertEqual(info["reason_code"],"")
        for bad,code in ((d.iloc[:-1],"STALE_CANDLE"),
                         (d.drop(d.index[10]),"CANDLE_GAP"),
                         (d.assign(confirm="0"),"NO_CLOSED"),
                         (d.assign(qv=0),"INVALID_VOLUME"),
                         (d.assign(low=-100),"INVALID_OHLC")):
            diagnosed,info=v9.closed_bars_diagnosed(bad,"1D",self.now)
            self.assertTrue(diagnosed.empty)
            self.assertTrue(v9.closed_bars(bad,"1D",self.now).empty)
            self.assertEqual(info["reason_code"],code)

    def test_crypto_only_and_target(self):
        for q in ["BTC-USDT-SWAP","SOL-USDT-SWAP","ETH-USDT-SWAP"]:
            self.assertTrue(v9.is_crypto_swap(q,"1"))
        for q,category in [("XAU-USDT-SWAP","4"),("AAPL-USDT-SWAP","3"),("SPX-USDT-SWAP","3"),("BTC-USDC-SWAP","1"),("UNKNOWN-USDT-SWAP",""),("IP-USDT-SWAP","3")]:
            self.assertFalse(v9.is_crypto_swap(q,category))
        state={"trades":[{"Strateji":"old"}]*240+[{"Strateji":v9.LABEL}]*99,"positions":[]}
        self.assertTrue(v9.may_open(state))
        state["positions"]=[{"strategy":v9.LABEL}]
        self.assertFalse(v9.may_open(state))
        self.assertEqual(v9.cohort_counts(state),(99,1))
        state["trades"]=[{"Strateji":"old"}]*240
        self.assertEqual(v9.MAX_POSITIONS,15)
        state["positions"]=[{"strategy":"old"}]*14
        self.assertTrue(v9.may_open(state))
        state["positions"].append({"strategy":"old"})
        self.assertFalse(v9.may_open(state))

    def test_worker_paper_integration_and_duplicate_guard(self):
        # Stub HTTP module if unavailable on the local build machine.
        if "requests" not in sys.modules:
            try:
                import requests
            except ImportError:
                sys.modules["requests"]=types.SimpleNamespace(RequestException=RuntimeError)
        os.environ.setdefault("SUPABASE_URL","https://example.invalid")
        os.environ.setdefault("SUPABASE_SECRET_KEY","offline-test")
        import worker
        c={"enabled":True,"strategy":v9.LABEL,"scan_count":60,"max_positions":15,"reward_ratio":3}
        s={"cash":1786.0638467635595,"trades":[{"Strateji":"old"}]*240,"positions":[],"seen":[]}
        universe=[{"id":"AAPL-USDT-SWAP","px":106,"vol":10000,"category":"3"},{"id":"BTC-USDT-SWAP","px":106,"vol":1000,"category":"1"}]
        with patch.object(worker,"candles",side_effect=lambda q,bar:daily(self.now) if bar=="1Dutc" else fib(self.now)) as candles, \
             patch.object(worker,"okx",return_value=[{"last":"106"}]) as okx, \
             patch.object(worker,"save"),patch.object(worker,"config_status"),patch.object(worker,"config",return_value=c):
            worker.scan_v9(s,c,universe,{},self.now)
            self.assertEqual(len(s["positions"]),1)
            p=s["positions"][0]
            self.assertEqual(p["inst"],"BTC-USDT-SWAP")
            self.assertEqual(p["strategy"],v9.LABEL)
            self.assertEqual(p["reward_ratio"],4)
            self.assertAlmostEqual((p["target"]-p["entry"])/(p["entry"]-p["stop"]),4)
            self.assertEqual(len(s["trades"]),240)
            self.assertLess(worker.stop_exposure(s["positions"])+p["entry_fee"],5.000001)
            self.assertTrue(all(call.args[0] != "AAPL-USDT-SWAP" for call in candles.call_args_list))
            self.assertTrue(all(call.args[0] == "/api/v5/market/ticker" for call in okx.call_args_list))
            worker.close(s,p,p["target"],"HEDEF")
            self.assertEqual(len(s["trades"]),241)
            self.assertEqual(s["trades"][-1]["Strateji"],v9.LABEL)
            worker.scan_v9(s,c,universe,{},self.now)
            self.assertEqual(len(s["positions"]),0)
            row=s["v9_data_health"]["pairs"]["BTC-USDT-SWAP"]
            self.assertEqual(row["scan_status"],"SKIPPED")
            self.assertEqual(row["last_result"],"OK")
            self.assertIsNotNone(row["stages"]["1Dutc"]["last_success_at"])

    def test_health_failed_pair_retry_and_success(self):
        if "requests" not in sys.modules:
            try:
                import requests
            except ImportError:
                sys.modules["requests"]=types.SimpleNamespace(RequestException=RuntimeError)
        os.environ.setdefault("SUPABASE_URL","https://example.invalid")
        os.environ.setdefault("SUPABASE_SECRET_KEY","offline-test")
        import worker
        c={"enabled":True,"strategy":v9.LABEL,"scan_count":60,"max_positions":15,"reward_ratio":4}
        s={"cash":1786.0638467635595,"trades":[{"Strateji":"old"}]*240,"positions":[],"seen":[]}
        universe=[{"id":"BTC-USDT-SWAP","px":106,"vol":1000,"category":"1"}]
        original=s["cash"]
        dates=daily(self.now)
        with patch.object(worker,"candles",return_value=dates.tail(100)),patch.object(worker,"save"),patch.object(worker,"config_status"):
            worker.scan_v9(s,c,universe,{},self.now)
        row=s["v9_data_health"]["pairs"]["BTC-USDT-SWAP"]
        self.assertEqual(row["last_result"],"ERROR")
        self.assertEqual(row["last_reason_code"],"INSUFFICIENT_HISTORY")
        self.assertEqual(row["stages"]["1Dutc"]["valid_closed"],100)
        self.assertIsNone(row["stages"]["1Dutc"]["last_success_at"])
        self.assertEqual(s["seen"],[])
        self.assertEqual(s["cash"],original)
        self.assertEqual(len(s["trades"]),240)
        dates=dates.assign(qv=100.)
        dates.loc[dates.index[-1],"qv"]=50.
        with patch.object(worker,"candles",return_value=dates),patch.object(worker,"save"),patch.object(worker,"config_status"):
            worker.scan_v9(s,c,universe,{},self.now)
        row=s["v9_data_health"]["pairs"]["BTC-USDT-SWAP"]
        self.assertEqual(row["last_result"],"OK")
        self.assertIsNotNone(row["last_success_at"])
        self.assertEqual(row["last_reason"],"")
        analysis=s["v9_signal_analysis"]
        self.assertEqual(len(analysis["samples"]),1)
        self.assertEqual(analysis["latest"]["BTC-USDT-SWAP"]["status"],"FILTERED")
        self.assertFalse(analysis["latest"]["BTC-USDT-SWAP"]["checks"]["D_VOL"])
        self.assertEqual(s["cash"],original)
        self.assertEqual(len(s["positions"]),0)

if __name__ == "__main__":
    unittest.main()
