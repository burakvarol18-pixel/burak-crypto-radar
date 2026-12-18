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

    def test_completed_only_and_freshness(self):
        d=fib(self.now)
        extra=d.iloc[[-1]].copy()
        extra["date"]+=pd.Timedelta(hours=4)
        extra["confirm"]="0"
        result=v9.closed_bars(pd.concat([d,extra]),"4h",self.now)
        self.assertEqual(len(result),len(d))
        self.assertTrue(v9.closed_bars(d.iloc[:-1],"4h",self.now).empty)
        self.assertTrue(v9.closed_bars(d.drop(d.index[4]),"4h",self.now).empty)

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

if __name__ == "__main__":
    unittest.main()
