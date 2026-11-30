import datetime
import json
import os
import re
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

TZ_TW = ZoneInfo("Asia/Taipei")
TW_VIX_HISTORY_FILE = "tw_vix_history.json"
DATA_OUTPUT_FILE = "data.json"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.taifex.com.tw/",
}


def fetch_with_retry(
    url: str,
    params: dict | None = None,
    headers: dict | None = None,
    timeout: int = 25,
    retries: int = 3,
    delay: float = 2.0,
    verify: bool = True,
) -> requests.Response:
    merged_headers = {**DEFAULT_HEADERS, **(headers or {})}
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(
                url,
                params=params,
                headers=merged_headers,
                timeout=timeout,
                verify=verify,
            )
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                sleep_sec = delay * attempt
                print(f"    重試 ({attempt}/{retries - 1}) 於 {sleep_sec:.1f}s 後: {exc}")
                time.sleep(sleep_sec)
    assert last_err is not None
    raise last_err


def effective_max_date(now_tw: datetime.datetime | None = None) -> str:
    """
    台灣時間 14:00 以前，當天尚未完成收盤結算，上限日期為前一日；
    14:00（含）以後，上限日期為當日。
    """
    now = now_tw or datetime.datetime.now(TZ_TW)
    if now.hour < 14:
        target = (now - datetime.timedelta(days=1)).date()
    else:
        target = now.date()
    return target.strftime("%Y-%m-%d")


def vix_to_gauge_score(
    vix_val: float,
    low_vix: float = 12.0,
    high_vix: float = 40.0,
) -> float:
    """
    VIX 愈低代表市場愈偏貪婪（分數高），VIX 愈高代表愈恐懼（分數低）。
    台股 VIX 波動區間通常較寬，建議呼叫時傳入 low_vix=14.0, high_vix=65.0。
    """
    if high_vix <= low_vix:
        return 50.0
    raw = (high_vix - float(vix_val)) / (high_vix - low_vix) * 100.0
    return round(float(np.clip(raw, 0.0, 100.0)), 1)


def vix_to_status(vix_val: float) -> str:
    if vix_val >= 50:
        return "極度恐懼"
    if vix_val >= 35:
        return "恐懼"
    if vix_val >= 22:
        return "中性"
    if vix_val >= 16:
        return "貪婪"
    return "極度貪婪"


def rsi(series: pd.Series, period: int = 6) -> float:
    s = pd.Series(series, dtype=float).dropna()
    if len(s) < period + 1:
        return 50.0
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0))
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    last_gain = float(avg_gain.iloc[-1])
    last_loss = float(avg_loss.iloc[-1])
    if last_loss == 0.0:
        return 100.0 if last_gain > 0.0 else 50.0
    rs = last_gain / last_loss
    val = 100.0 - (100.0 / (1.0 + rs))
    return round(float(np.clip(val, 0.0, 100.0)), 1)


def load_and_merge_tw_vix_history(new_map: dict[str, float], max_date: str) -> dict[str, float]:
    history: dict[str, float] = {}
    if os.path.exists(TW_VIX_HISTORY_FILE):
        try:
            with open(TW_VIX_HISTORY_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                for k, v in loaded.items():
                    if isinstance(k, str) and k <= max_date and v is not None:
                        history[k] = round(float(v), 2)
        except Exception as exc:
            print(f"  讀取 {TW_VIX_HISTORY_FILE} 略過: {exc}")

    for k, v in new_map.items():
        if isinstance(k, str) and k <= max_date and v is not None:
            history[k] = round(float(v), 2)

    sorted_history = dict(sorted(history.items(), key=lambda x: x[0]))
    with open(TW_VIX_HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(sorted_history, f, ensure_ascii=False, indent=2)
    return sorted_history


def fetch_finmind(dataset: str, data_id: str | None, start_date: str, end_date: str) -> pd.DataFrame:
    url = "https://api.finmindtrade.com/api/v4/data"
    params = {
        "dataset": dataset,
        "start_date": start_date,
        "end_date": end_date,
    }
    if data_id:
        params["data_id"] = data_id
    resp = fetch_with_retry(url, params=params, timeout=25,
