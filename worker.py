"""V9 Render cron paper worker. Public OKX data only; NO real orders."""
import os,json
from datetime import datetime,timezone
import numpy as np,pandas as pd,requests
import strategy_v9 as v9
U=os.environ["SUPABASE_URL"].rstrip("/"); K=os.environ["SUPABASE_SECRET_KEY"]; A="burak_paper_main"
H={"User-Agent":"BurakCryptoRadarWorker/9.0","accept":"application/json"}
def okx(path,p=None):
 r=requests.get("https://www.okx.com"+path,params=p,headers=H,timeout=18);r.raise_for_status();x=r.json()
 if x.get("code")!="0":raise RuntimeError(str(x.get("msg")))
 return x.get("data",[])
def uni():
 ins=okx("/api/v5/public/instruments",{"instType":"SWAP"});ticks={x["instId"]:x for x in okx("/api/v5/market/tickers",{"instType":"SWAP"})};z=[]
 for i in ins:
  q=i.get("instId","");t=ticks.get(q)
  if i.get("state")!="live" or not q.endswith("-USDT-SWAP") or not t:continue
  try:px=float(t["last"]);v=px*float(t.get("volCcy24h") or 0)
  except:continue
  if px>0 and v>0:z.append({"id":q,"px":px,"vol":v,"category":str(i.get("instCategory",""))})
 return sorted(z,key=lambda x:x["vol"],reverse=True)
def candles(q,bar="1H"):
 x=okx("/api/v5/market/candles",{"instId":q,"bar":bar,"limit":"300"});x=[r for r in x if len(r)>=9]
 d=pd.DataFrame(x,columns=["ts","open","high","low","close","volume","vc","qv","confirm"])
 for c in ["open","high","low","close","qv"]:d[c]=pd.to_numeric(d[c],errors="coerce")
 d["date"]=pd.to_datetime(pd.to_numeric(d.ts),unit="ms",utc=True)
 return d.sort_values("date").dropna(subset=["open","high","low","close"]).reset_index(drop=True)
def signal(d,sens,period):
 c=d.close.astype(float);h=d.high.astype(float);l=d.low.astype(float);prev=c.shift();tr=pd.concat([h-l,(h-prev).abs(),(l-prev).abs()],axis=1).max(axis=1)
 atr=pd.Series(np.nan,index=d.index,dtype=float)
 if len(d)>=period:
  atr.iloc[period-1]=tr.iloc[:period].mean()
  for i in range(period,len(d)):atr.iloc[i]=(atr.iloc[i-1]*(period-1)+tr.iloc[i])/period
 stops=np.full(len(d),np.nan);buy=np.zeros(len(d),bool);sell=np.zeros(len(d),bool)
 for i in range(len(d)):
  if not np.isfinite(atr.iloc[i]):continue
  old=stops[i-1] if i and np.isfinite(stops[i-1]) else 0.;p=float(c.iloc[i]);pp=float(c.iloc[i-1]) if i else np.nan;loss=sens*float(atr.iloc[i])
  st=max(old,p-loss) if p>old and pp>old else min(old,p+loss) if p<old and pp<old else p-loss if p>old else p+loss;stops[i]=st
  if i and np.isfinite(stops[i-1]):buy[i]=p>st and pp<=old;sell[i]=p<st and pp>=old
 return (1 if buy[-1] else -1 if sell[-1] else 0)
def radar_signal(d):
 # Matches app.py technical() default enabled EMA/MACD/DI/ADX/RSI/volume checks; closed 1H candles only.
 close=d.close.astype(float);high=d.high.astype(float);low=d.low.astype(float);vol=d.qv.astype(float)
 e20=close.ewm(span=20,adjust=False).mean();e50=close.ewm(span=50,adjust=False).mean()
 delta=close.diff();gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False).mean();loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
 rsi=100-100/(1+gain/loss.replace(0,np.nan))
 macd=close.ewm(span=12,adjust=False).mean()-close.ewm(span=26,adjust=False).mean();ms=macd.ewm(span=9,adjust=False).mean()
 up=high.diff();down=-low.diff();pdm=up.where((up>down)&(up>0),0.);mdm=down.where((down>up)&(down>0),0.)
 tr=pd.concat([high-low,(high-close.shift()).abs(),(low-close.shift()).abs()],axis=1).max(axis=1)
 atr=tr.ewm(alpha=1/14,adjust=False).mean().replace(0,np.nan)
 pdi=100*pdm.ewm(alpha=1/14,adjust=False).mean()/atr;mdi=100*mdm.ewm(alpha=1/14,adjust=False).mean()/atr
 adx=(100*(pdi-mdi).abs()/(pdi+mdi).replace(0,np.nan)).ewm(alpha=1/14,adjust=False).mean()
 v=vol.iloc[-1]/vol.iloc[-21:-1].mean() if vol.iloc[-21:-1].mean()>0 else np.nan
 if not np.isfinite(v) or not np.isfinite(adx.iloc[-1]) or not np.isfinite(rsi.iloc[-1]):return 0
 common=adx.iloc[-1]>=20 and v>=1.2
 lng=common and close.iloc[-1]>e20.iloc[-1]>e50.iloc[-1] and macd.iloc[-1]>ms.iloc[-1] and pdi.iloc[-1]>mdi.iloc[-1] and 45<=rsi.iloc[-1]<=68
 sht=common and close.iloc[-1]<e20.iloc[-1]<e50.iloc[-1] and macd.iloc[-1]<ms.iloc[-1] and mdi.iloc[-1]>pdi.iloc[-1] and 32<=rsi.iloc[-1]<=55
 return 1 if lng and not sht else -1 if sht and not lng else 0
def fib_ok(d,price,direction,limit=1.0):
 closed=d[d.confirm=="1"].tail(100)
 if len(closed)<30:return False
 hi=float(closed.high.max());lo=float(closed.low.min());prev=closed.close.shift()
 tr=pd.concat([closed.high-closed.low,(closed.high-prev).abs(),(closed.low-prev).abs()],axis=1).max(axis=1)
 atr=float(tr.ewm(alpha=1/14,adjust=False).mean().iloc[-1])
 if hi<=lo or not np.isfinite(atr) or atr<=0:return False
 levels=sorted(lo+(hi-lo)*x for x in (0,.236,.382,.5,.618,.786,1))
 eligible=[x for x in levels if x<=price] if direction==1 else [x for x in levels if x>=price]
 return bool(eligible) and abs(price-(max(eligible) if direction==1 else min(eligible)))/atr<=limit
def btc_long_trend_ok():
 # Require BOTH confirmed 4H and UTC daily BTC closes above EMA200 trend.
 # Use completed bars only; unavailable data fails closed for LONG.
 for bar in ("4H","1Dutc"):
  d=candles("BTC-USDT-SWAP",bar)
  d=d[d.confirm=="1"].reset_index(drop=True)
  if len(d)<210:return False
  close=d.close.astype(float)
  ema50=close.ewm(span=50,adjust=False).mean().iloc[-1]
  ema200=close.ewm(span=200,adjust=False).mean().iloc[-1]
  if not np.isfinite(ema50) or not np.isfinite(ema200) or ema50<=ema200:return False
 return True
def hdr():return {"apikey":K,"Authorization":"Bearer "+K,"Content-Type":"application/json"}
def config():
 r=requests.get(U+"/rest/v1/paper_bot_config",headers=hdr(),params={"account_id":"eq."+A},timeout=15);r.raise_for_status();x=r.json()
 if not x:raise RuntimeError("paper_bot_config missing")
 return x[0]
def config_status(c,status,msg):
 # Only update worker-owned status fields, not stale strategy/settings.
 stamp=datetime.now(timezone.utc).isoformat(timespec="seconds")
 row={"last_run_at":stamp,"last_status":status,"last_message":("V9 | crypto_category=1 | "+msg)[:300]}
 r=requests.patch(U+"/rest/v1/paper_bot_config",headers=hdr(),params={"account_id":"eq."+A},json=row,timeout=15);r.raise_for_status()
def clear_manual(inst):
 # Clear the exact processed request; don't erase a newly queued different request.
 r=requests.patch(U+"/rest/v1/paper_bot_config",headers=hdr(),params={"account_id":"eq."+A,"manual_close_inst":"eq."+inst},json={"manual_close_inst":None},timeout=15);r.raise_for_status()
def load():
 r=requests.get(U+"/rest/v1/paper_trading_state",headers=hdr(),params={"account_id":"eq."+A},timeout=15);r.raise_for_status();x=r.json()
 if not x:raise RuntimeError("paper state missing")
 return x[0]["state"]
def save(s):
 h=hdr();h["Prefer"]="resolution=merge-duplicates,return=minimal";safe=json.loads(json.dumps(s,allow_nan=False))
 r=requests.post(U+"/rest/v1/paper_trading_state",headers=h,params={"on_conflict":"account_id"},json=[{"account_id":A,"state":safe}],timeout=15);r.raise_for_status()
def close(s,p,px,why):
 fee=p["notional"]*(px/p["entry"])*.0005;pnl=p["direction"]*p["notional"]*(px/p["entry"]-1)-p["entry_fee"]-fee
 s["cash"]+=p["margin"]+p["direction"]*p["notional"]*(px/p["entry"]-1)-fee
 trade={"Parite":p["inst"],"Yön":"LONG" if p["direction"]==1 else "SHORT","Strateji":p["strategy"],"Risk/Ödül":p.get("reward_ratio",2),"Giriş UTC":p["time"],"Çıkış UTC":datetime.now(timezone.utc).isoformat(timespec="seconds"),"Giriş":p["entry"],"Çıkış":px,"Net P&L (USDT)":round(pnl,4),"Çıkış nedeni":why}
 if p.get("strategy")==v9.LABEL:
  trade.update(p.get("v9_evidence",{}))
 s["trades"].append(trade);s["positions"].remove(p)

def stop_exposure(positions):
 # Potential remaining loss at stops, including estimated exit fees; conservative and non-negative.
 return sum(max(0.,p["direction"]*p["notional"]*(p["entry"]-p["stop"])/p["entry"] + p["notional"]*(p["stop"]/p["entry"])*.0005) for p in positions)
def health_stamp():
 return datetime.now(timezone.utc).isoformat(timespec="seconds")
def health_record(pair,stage,ok,reason_code="",reason="",**details):
 # Persist diagnostics only; never change entry, exit or sizing conditions.
 stamp=health_stamp()
 stages=pair.setdefault("stages",{})
 previous=stages.get(stage,{})
 stages[stage]={"status":"OK" if ok else "ERROR","last_attempt_at":stamp,
  "last_success_at":stamp if ok else previous.get("last_success_at"),
  "reason_code":reason_code,"reason":reason,**details}
 pair.update({"last_result":"OK" if ok else "ERROR","last_stage":stage,
  "last_reason_code":reason_code,"last_reason":reason,"last_checked_at":stamp})
 if ok:pair["last_success_at"]=stamp
def health_candles(pair,q,bar,interval,now,minimum):
 d,info=v9.closed_bars_diagnosed(candles(q,bar),interval,now)
 if len(d)<minimum:
  code=info["reason_code"] or "INSUFFICIENT_HISTORY"
  reason=info["reason"] or f"{len(d)} geçerli kapanmış mum var; en az {minimum} gerekli."
  health_record(pair,bar,False,code,reason,received_closed=info["received_closed"],valid_closed=len(d),minimum=minimum)
 else:
  health_record(pair,bar,True,received_closed=info["received_closed"],valid_closed=len(d),minimum=minimum)
 return d
def health_exception(pair,stage,exc):
 # Don't store raw request headers, URLs, or arbitrary exception contents.
 if isinstance(exc,requests.RequestException):
  response=getattr(exc,"response",None)
  status=getattr(response,"status_code",None)
  code="API_ERROR"
  reason=f"HTTP/API isteği başarısız ({type(exc).__name__}"+(f", HTTP {status}" if status is not None else "")+")."
 elif isinstance(exc,RuntimeError):
  code="API_ERROR";reason="API veya veri kontrolü başarısız (RuntimeError)."
 else:
  code="INVALID_RESPONSE";reason=f"Veri okunamadı veya geçersiz yanıt ({type(exc).__name__})."
 health_record(pair,stage,False,code,reason)

def signal_record(analysis,q,key,status,diagnostic,reason="",replay=False):
 # Same mode + parite + closed 4H bar = one sample, even on retries every 5 minutes.
 mode=v9.normalize_volume_mode(key.split("|",1)[0].partition("@")[2] or "ALL_ON")
 disabled=dict(diagnostic.get("disabled_checks",{}))
 checks=dict(diagnostic.get("checks",{}))
 blocker=diagnostic.get("first_blocker","")
 record={"status":status,"bar":key.split("|",2)[-1],"checked_at":health_stamp(),
  "checks":checks,"disabled_checks":disabled,"volume_mode":mode,"metrics":dict(diagnostic.get("metrics",{})),
  "first_blocker":blocker,"reason":reason,"scan_status":"CHECKED","replay":replay}
 analysis["latest"][q]=record
 # Compact history permits per-filter analytics without storing full candles.
 analysis["samples"][key]={"status":status,"checks":checks,"disabled_checks":disabled,"volume_mode":mode,"first_blocker":blocker,"replay":replay}

def replay_signal_diagnostics(analysis,q,key,now,volume_mode="ALL_ON"):
 # Previously processed bar: backfill only the diagnostic record, never enter or alter seen.
 diag={"checks":{},"metrics":{},"first_blocker":""};probe={};stage="1Dutc"
 try:
  d=health_candles(probe,q,"1Dutc","1D",now,210)
  if len(d)<210:
   signal_record(analysis,q,key,"DATA_ERROR",diag,probe.get("last_reason",""),replay=True);return
  direction,_,diag=v9.daily_direction_diagnosed(d,volume_mode);diag["metrics"]["direction"]=direction
  if not direction:
   signal_record(analysis,q,key,"FILTERED",diag,replay=True);return
  stage="4H";d4=health_candles(probe,q,"4H","4h",now,40)
  if len(d4)<40:
   signal_record(analysis,q,key,"DATA_ERROR",diag,probe.get("last_reason",""),replay=True);return
  result,entry=v9.entry_signal_diagnosed(d4,direction,volume_mode)
  diag["checks"].update(entry["checks"]);diag["disabled_checks"].update(entry["disabled_checks"]);diag["metrics"].update(entry["metrics"]);diag["first_blocker"]=entry["first_blocker"]
  signal_record(analysis,q,key,"SIGNAL_REPLAY" if result else "FILTERED",diag,
   "Daha önce işlenmiş mum; yalnızca analiz, yeni pozisyon yok.",replay=True)
 except (ValueError,KeyError,TypeError,IndexError,RuntimeError,requests.RequestException) as exc:
  health_exception(probe,stage,exc)
  signal_record(analysis,q,key,"DATA_ERROR",diag,probe.get("last_reason",""),replay=True)

def scan_v9(s,c,u,quotes,now):
 # Volume mode is the only optional V9 signal rule. Other test parameters stay fixed.
 volume_mode=v9.normalize_volume_mode(c.get("v9_volume_mode","ALL_ON"))
 n=max(1,min(60,int(c.get("scan_count",60))))
 m=min(v9.MAX_POSITIONS,max(1,int(c.get("max_positions",v9.MAX_POSITIONS))))
 rr=v9.REWARD_RATIO
 today=now.strftime("%Y-%m-%d");s.setdefault("seen",[])
 if s.get("day")!=today:
  s["day"]=today
  s["day_start"]=s["cash"]+sum(p["margin"]+p["direction"]*p["notional"]*(quotes.get(p["inst"],p["entry"])/p["entry"]-1) for p in s["positions"])
 eq=s["cash"]+sum(p["margin"]+p["direction"]*p["notional"]*(quotes.get(p["inst"],p["entry"])/p["entry"]-1) for p in s["positions"])
 closed,active=v9.cohort_counts(s)
 health=None;analysis=None
 def finish(status,msg):
  closed,active=v9.cohort_counts(s)
  s["seen"]=s["seen"][-1500:]
  s["last_scan"]=datetime.now(timezone.utc).isoformat(timespec="seconds")
  if health is not None:
   health["completed_at"]=s["last_scan"]
   health["run_status"]=status
   s["v9_data_health"]=health
  if analysis is not None:
   analysis["completed_at"]=s["last_scan"]
   analysis["samples"]=dict(sorted(analysis["samples"].items(),key=lambda item:(item[0].split("|",2)[-1],item[0]))[-v9.SIGNAL_HISTORY_LIMIT:])
   s["v9_signal_analysis"]=analysis
  save(s)
  msg=f"{v9.LABEL} | volume_mode={volume_mode} max_positions={m} closed={closed}/100 active={active} | "+msg
  config_status(c,status,msg);print(status+" "+msg)
 if closed>=v9.TARGET_CLOSED:
  finish("TEST_COMPLETE","100 kapanış tamamlandı; yeni giriş yok.");return
 if closed+active>=v9.TARGET_CLOSED:
  finish("TARGET_PENDING","Son açık işlemlerin kapanması bekleniyor.");return
 if s["day_start"]-eq>=15:
  finish("DAILY_STOP","Günlük 15 USDT zarar eşiği; yeni giriş yok.");return
 universe=[x for x in u if v9.is_crypto_swap(x["id"],x.get("category"))][:n]
 # Keep the most recent observations for the current universe only. Cached/skipped
 # pairs retain previous success and error metadata; do not invent a new check.
 old=s.get("v9_data_health",{})
 old_pairs=old.get("pairs",{}) if isinstance(old,dict) else {}
 pairs={}
 for x in universe:
  q=x["id"]
  pair=old_pairs.get(q,{})
  pairs[q]={**pair,"scan_status":"NOT_CHECKED","scan_note":"Bu turda henüz değerlendirilmedi."}
 health={"version":1,"started_at":health_stamp(),"universe":[x["id"] for x in universe],"pairs":pairs}
 old_analysis=s.get("v9_signal_analysis",{})
 old_latest=old_analysis.get("latest",{})
 analysis={"version":2,"volume_mode":volume_mode,"started_at":old_analysis.get("started_at") or health_stamp(),
  "latest":{q:{**old_latest.get(q,{}),"scan_status":"NOT_CHECKED"} for q in pairs},
  "samples":dict(old_analysis.get("samples",{})),"universe":[x["id"] for x in universe]}
 opened=checked=trend_pass=signals=errors=skipped=0
 replay_queue=[]
 seen=set(s["seen"])
 expected=str(pd.Timestamp(now).floor("4h")-pd.Timedelta(hours=4))
 for x in universe:
  if not v9.may_open(s) or len(s["positions"])>=m or s["cash"]<10:break
  q=x["id"];key=f"V9{'@'+volume_mode if volume_mode!='ALL_ON' else ''}|{q}|{expected}";pair=pairs[q]
  already_closed=any(t.get("Strateji")==v9.LABEL and t.get("Parite")==q and t.get("V9 Sinyal mumu UTC")==expected for t in s["trades"])
  has_position=any(p["inst"]==q for p in s["positions"])
  if key in seen or has_position or already_closed:
   pair.update({"scan_status":"SKIPPED","scan_note":"Aynı 4H mumunda daha önce değerlendirildi." if key in seen else "Açık pozisyon mevcut." if has_position else "Bu mumda pozisyon açılıp kapatılmış."})
   analysis["latest"][q]["scan_status"]="SKIPPED"
   # One diagnostic-only recheck when upgrading, not a second trade attempt.
   if key in seen and key not in analysis["samples"] and not has_position and not already_closed:
    replay_queue.append((q,key))
   skipped+=1;continue
  pair.update({"scan_status":"CHECKED","scan_note":"Bu turda veri kontrolü yapıldı."})
  stage="1Dutc";diag={"checks":{},"metrics":{},"first_blocker":""}
  try:
   d=health_candles(pair,q,"1Dutc","1D",now,210)
   if len(d)<210:
    signal_record(analysis,q,key,"DATA_ERROR",diag,pair.get("last_reason",""));errors+=1;continue
   direction,daily_volume,diag=v9.daily_direction_diagnosed(d,volume_mode);checked+=1
   diag["metrics"]["direction"]=direction
   if not direction:
    signal_record(analysis,q,key,"FILTERED",diag)
    s["seen"].append(key);seen.add(key);continue
   trend_pass+=1
   stage="4H"
   d4=health_candles(pair,q,"4H","4h",now,40)
   if len(d4)<40:
    signal_record(analysis,q,key,"DATA_ERROR",diag,pair.get("last_reason",""));errors+=1;continue
   result,entry_diag=v9.entry_signal_diagnosed(d4,direction,volume_mode)
   diag["checks"].update(entry_diag["checks"]);diag["disabled_checks"].update(entry_diag["disabled_checks"]);diag["metrics"].update(entry_diag["metrics"])
   diag["first_blocker"]=entry_diag["first_blocker"]
   if not result:
    signal_record(analysis,q,key,"FILTERED",diag)
    s["seen"].append(key);seen.add(key);continue
   signals+=1
   # Only enter on a fresh public ticker and while still in the same 4H window.
   if pd.Timestamp.now(tz="UTC").floor("4h") != pd.Timestamp(now).floor("4h"):
    signal_record(analysis,q,key,"WINDOW_CHANGED",diag,"Yeni 4H mumuna geçildi.");break
   stage="ticker"
   ticker=okx("/api/v5/market/ticker",{"instId":q})
   if not ticker:
    health_record(pair,stage,False,"EMPTY_TICKER","Güncel fiyat yanıtı boş.")
    signal_record(analysis,q,key,"DATA_ERROR",diag,pair.get("last_reason",""));errors+=1;continue
   px=float(ticker[0]["last"]);atr=result["atr"]
   if not np.isfinite(px) or px<=0:
    health_record(pair,stage,False,"INVALID_TICKER","Güncel fiyat geçersiz.")
    signal_record(analysis,q,key,"DATA_ERROR",diag,pair.get("last_reason",""));errors+=1;continue
   health_record(pair,stage,True)
   # Do not chase a stale signal; if price returns, allow the next scan to re-evaluate.
   diag["checks"]["PRICE"]=bool(abs(px-result["signal_close"])<=.25*atr)
   diag["metrics"]["price_distance_atr"]=float(abs(px-result["signal_close"])/atr)
   if abs(px-result["signal_close"])>.25*atr:
    diag["first_blocker"]="PRICE";signal_record(analysis,q,key,"WAIT_PRICE",diag);continue
   s["seen"].append(key);seen.add(key)
   stop=px-direction*1.5*atr;target=px+direction*1.5*rr*atr
   if min(stop,target)<=0:
    diag["checks"]["RISK"]=False;diag["first_blocker"]="RISK"
    signal_record(analysis,q,key,"RISK_BLOCKED",diag,"Stop veya hedef fiyat geçersiz.");continue
   frac=1.5*atr/px
   eq=s["cash"]+sum(p["margin"] for p in s["positions"])
   reserved=sum(p["margin"] for p in s["positions"]);avail=max(0.,eq*.8-reserved)
   # 5 USDT modeled loss per trade, including entry and estimated stop fees.
   loss_fraction=frac+.0005*(1+stop/px)
   remaining=max(0.,15-stop_exposure(s["positions"])-sum(p.get("entry_fee",0.) for p in s["positions"]))
   notional=min(5/loss_fraction,remaining/loss_fraction,eq*5*min(.16,.8/m),avail*5,s["cash"]*5*.95)
   margin=notional/5;fee=notional*.0005
   if notional<10 or margin+fee>s["cash"]:
    diag["checks"]["RISK"]=False;diag["first_blocker"]="RISK"
    signal_record(analysis,q,key,"RISK_BLOCKED",diag,"Risk bütçesi, nakit veya minimum işlem büyüklüğü.");continue
   diag["checks"]["RISK"]=True
   # If user paused/changed the strategy during a long scan, stop adding positions.
   stage="config"
   latest=config()
   if not latest.get("enabled") or latest.get("strategy")!=v9.LABEL or v9.normalize_volume_mode(latest.get("v9_volume_mode","ALL_ON"))!=volume_mode:
    signal_record(analysis,q,key,"PAUSED",diag,"Ayar değişti veya bot duraklatıldı.");break
   evidence={"V9 Günlük hacim x":round(daily_volume,4),"V9 4H hacim x":round(result["entry_volume_ratio"],4),
    "V9 Düzeltme/impuls hacim":round(result["correction_volume_ratio"],4),"V9 Fib alt":result["zone_low"],
    "V9 Fib üst":result["zone_high"],"V9 Swing başlangıcı":result["anchor_start"],"V9 Swing bitişi":result["anchor_end"],
    "V9 Sinyal mumu UTC":result["bar"],"V9 Hacim Modu":volume_mode}
   s["cash"]-=margin+fee
   s["positions"].append({"inst":q,"strategy":v9.LABEL,"risk_guard":"V9-paper-stop-15USDT","direction":direction,
    "entry":px,"stop":stop,"target":target,"reward_ratio":rr,"notional":notional,"margin":margin,"entry_fee":fee,
    "time":datetime.now(timezone.utc).isoformat(timespec="seconds"),"bar":result["bar"],"v9_evidence":evidence})
   opened+=1
   signal_record(analysis,q,key,"OPENED",diag)
  except (ValueError,KeyError,TypeError,IndexError,RuntimeError,requests.RequestException) as exc:
   health_exception(pair,stage,exc)
   signal_record(analysis,q,key,"DATA_ERROR",diag,pair.get("last_reason",""))
   errors+=1;print(f"V9 data skip {q}: {type(exc).__name__}")
 # Backfill after normal entry decisions, so diagnostics cannot delay those entries.
 for q,key in replay_queue:
  if pd.Timestamp.now(tz="UTC").floor("4h") != pd.Timestamp(now).floor("4h"):break
  replay_signal_diagnostics(analysis,q,key,now,volume_mode)
 status="DATA_ERROR" if (not universe or (errors and not checked and not skipped and len(s["positions"])<m)) else "OK"
 finish(status,f"eligible={len(universe)} checked={checked} trend={trend_pass} signals={signals} opened={opened} skipped={skipped} data_errors={errors}")

def main():
 s=load();c=config();u=uni();quotes={x["id"]:x["px"] for x in u}
 manual=str(c.get("manual_close_inst") or "").strip()
 if manual:
  p=next((x for x in s.get("positions",[]) if x.get("inst")==manual),None);px=quotes.get(manual)
  if p is not None and px:
   close(s,p,px,"MANUEL");save(s);clear_manual(manual)
  elif p is None:
   clear_manual(manual)
 for p in list(s.get("positions",[])):
  px=quotes.get(p["inst"])
  if not px:continue
  a=px<=p["stop"] if p["direction"]==1 else px>=p["stop"];b=px>=p["target"] if p["direction"]==1 else px<=p["target"]
  if a or b:close(s,p,px,"STOP" if a else "HEDEF")
 if not bool(c.get("enabled",False)):save(s);config_status(c,"PAUSED","Worker çalıştı; yeni girişler duraklatılmış.");print("disabled; exits checked");return
 mode=c.get("strategy","NKRAL1")
 if mode==v9.LABEL:
  scan_v9(s,c,u,quotes,datetime.now(timezone.utc));return
 if mode not in ("NKRAL1","Mevcut Radar"):raise RuntimeError("Unsupported paper strategy")
 if mode=="Mevcut Radar" and sum(t.get("Strateji")=="Mevcut Radar + Fib + BTC LONG" for t in s.get("trades",[]))>=100:
  save(s);config_status(c,"TEST_COMPLETE","BTC LONG filtreli Radar 100 kapanmış işleme ulaştı; yeni giriş durduruldu.");return
 n=max(1,min(60,int(c.get("scan_count",30))));m=max(1,min(50,int(c.get("max_positions",5))));rr=max(2,min(5,int(c.get("reward_ratio",2))));sens=float(c.get("nk_sens",1));period=int(c.get("nk_atr",10))
 now=datetime.now(timezone.utc);today=now.strftime("%Y-%m-%d");s.setdefault("seen",[])
 if s.get("day")!=today:s["day"]=today;s["day_start"]=s["cash"]+sum(p["margin"] for p in s["positions"])
 eq=s["cash"]+sum(p["margin"]+p["direction"]*p["notional"]*(quotes.get(p["inst"],p["entry"])/p["entry"]-1) for p in s["positions"])
 if s["day_start"]-eq>=15:save(s);config_status(c,"DAILY_STOP","Günlük 15 USDT zarar eşiği; yeni giriş yok.");print("daily loss stop");return
 opened=0
 # Fetch BTC regime once per scan. If unavailable, reject LONG, preserve SHORT.
 try: btc_long_allowed=btc_long_trend_ok() if mode=="Mevcut Radar" else False
 except (ValueError,KeyError,TypeError,IndexError,requests.RequestException):btc_long_allowed=False
 for x in u[:n]:
  if len(s["positions"])>=m or s["cash"]<10:break
  q=x["id"]
  if any(p["inst"]==q for p in s["positions"]):continue
  try:
   d=candles(q);d=d[d.confirm=="1"].reset_index(drop=True)
   if len(d)<210:continue
   bar=str(d.iloc[-1].date);key=q+"|"+bar
   if key in s["seen"]:continue
   direction=radar_signal(d) if mode=="Mevcut Radar" else signal(d,sens,period);s["seen"].append(key)
   if not direction:continue
   if mode=="Mevcut Radar" and direction==1 and not btc_long_allowed:continue
   # V8.2: 4H NKRAL trend confirmation. Keep R:R unchanged; only aligned 1H/4H signals may enter.
   if mode=="Mevcut Radar":
    signal_price=float(d.close.iloc[-1])
    if not fib_ok(d,signal_price,direction):continue
    d4fib=candles(q,"4H")
    if not fib_ok(d4fib,signal_price,direction):continue
   if mode=="NKRAL1":
    d4=candles(q,"4H");d4=d4[d4.confirm=="1"].reset_index(drop=True)
    if len(d4)<210:continue
    trend4=signal(d4,sens,period)
    if trend4!=direction:continue
   cp=d.close.astype(float);tr=pd.concat([d.high-d.low,(d.high-cp.shift()).abs(),(d.low-cp.shift()).abs()],axis=1).max(axis=1);atr=float(tr.ewm(alpha=1/14,adjust=False).mean().iloc[-1]);px=x["px"]
   if not np.isfinite(atr) or atr<=0:continue
   stop=px-direction*1.5*atr;target=px+direction*1.5*rr*atr
   if stop<=0 or target<=0:continue
   frac=1.5*atr/px;eq=s["cash"]+sum(p["margin"] for p in s["positions"]);reserved=sum(p["margin"] for p in s["positions"]);avail=max(0.,eq*.8-reserved);notional=min(5/frac,eq*5*min(.16,.8/m),avail*5,s["cash"]*5*.95);margin=notional/5;fee=notional*.0005
   projected_loss=notional*frac + notional*(stop/px)*.0005
   if stop_exposure(s["positions"])+projected_loss>15.:continue
   if margin+fee>s["cash"] or notional<10:continue
   s["cash"]-=margin+fee;s["positions"].append({"inst":q,"strategy":("Mevcut Radar + Fib + BTC LONG" if mode=="Mevcut Radar" else "NKRAL1+4H"),"risk_guard":"V8.3-open-stop-15USDT","direction":direction,"entry":px,"stop":stop,"target":target,"reward_ratio":rr,"notional":notional,"margin":margin,"entry_fee":fee,"time":now.isoformat(timespec="seconds"),"bar":bar});opened+=1
  except (ValueError,KeyError,TypeError,IndexError,requests.RequestException):continue
 s["seen"]=s["seen"][-1500:];s["last_scan"]=now.isoformat(timespec="seconds");save(s);msg=f"opened={opened} positions={len(s['positions'])} BTC_LONG={btc_long_allowed if mode=='Mevcut Radar' else 'n/a'}";config_status(c,"OK",msg);print("OK "+msg)
if __name__=="__main__":main()
