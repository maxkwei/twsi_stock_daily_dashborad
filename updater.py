import json
import os
import re
import time
from datetime import datetime, timedelta
from io import StringIO
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

TW_TZ = ZoneInfo("Asia/Taipei")
HISTORY_FILE = "tw_vix_history.json"
DATA_FILE = "data.json"


def fetch_with_retry(
    url: str,
    params: dict | None = None,
    headers: dict | None = None,
    timeout: int = 25,
    retries: int = 3,
    backoff: float = 2.0,
) -> requests.Response:
    """帶重試與退避的 HTTP GET，可緩解偶發 DNS 失敗或連線逾時。"""
    default_headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Referer": "https://www.taifex.com.tw/",
    }
    merged_headers = {**default_headers, **(headers or {})}
    last_err: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(
                url, params=params, headers=merged_headers, timeout=timeout
            )
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                sleep_sec = backoff * attempt
                print(
                    f"  [Retry {attempt}/{retries}] 請求失敗 ({url}): {exc}，"
                    f"{sleep_sec:.1f}s 後重試..."
                )
                time.sleep(sleep_sec)

    assert last_err is not None
    raise last_err


def effective_max_date(now_tw: datetime | None = None) -> str:
    """台灣時間 14:00 前以昨日為上限，14:00 後以當日為上限。"""
    now = now_tw or datetime.now(TW_TZ)
    cutoff = now.replace(hour=14, minute=0, second=0, microsecond=0)
    target_dt = now if now >= cutoff else (now - timedelta(days=1))
    return target_dt.strftime("%Y-%m-%d")


def vix_to_gauge_score(
    vix_val: float, low_vix: float = 12.0, high_vix: float = 40.0
) -> float:
    """將 VIX 轉換為 0~100 儀表板分數（VIX 越低越樂觀、越高越恐懼）。"""
    if high_vix <= low_vix:
        return 50.0
    raw = (high_vix - float(vix_val)) / (high_vix - low_vix) * 100.0
    return round(float(np.clip(raw, 0.0, 100.0)), 1)


def vix_status_label(score: float) -> str:
    if score >= 75:
        return "極度貪婪"
    if score >= 55:
        return "貪婪"
    if score >= 45:
        return "中性"
    if score >= 25:
        return "恐懼"
    return "極度恐懼"


def load_and_merge_tw_vix_history(new_map: dict[str, float]) -> dict[str, float]:
    """讀取現有合法 JSON 歷史紀錄，合併新抓到的日期後寫回 JSON 檔。"""
    history: dict[str, float] = {}

    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                for k, v in loaded.items():
                    if isinstance(k, str) and isinstance(v, (int, float)):
                        val = float(v)
                        if not np.isnan(val) and val > 0:
                            history[k] = round(val, 2)
            else:
                print(f"  警告: {HISTORY_FILE} 根節點非 dict，已重置。")
        except Exception as e:
            print(f"  讀取 {HISTORY_FILE} 略過: {e}")

    for date_str, val in new_map.items():
        if val is not None and not np.isnan(val) and float(val) > 0:
            history[date_str] = round(float(val), 2)

    sorted_history = dict(sorted(history.items(), key=lambda item: item[0]))

    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(sorted_history, f, ensure_ascii=False, indent=2)

    return sorted_history


def _normalize_date_str(raw: str) -> str:
    """將 YYYY/MM/DD 或 YYYY-MM-DD 統一轉為 YYYY-MM-DD。"""
    s = raw.replace("/", "-").strip()
    m = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})$", s)
    if not m:
        return ""
    y, mo, d = m.groups()
    return f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"


def _parse_vix_from_html_tables(html_text: str, max_date: str) -> dict[str, float]:
    """從網頁 HTML 表格擷取 { 'YYYY-MM-DD': float }。"""
    parsed: dict[str, float] = {}
    if not html_text or "<table" not in html_text.lower():
        return parsed

    try:
        tables = pd.read_html(StringIO(html_text))
    except Exception:
        return parsed

    for df in tables:
        if df is None or df.empty or df.shape[1] < 2:
            continue
        for _, row in df.iterrows():
            cells = [str(c).strip() for c in row.tolist() if pd.notna(c)]
            date_val = ""
            num_val: float | None = None
            for cell in cells:
                norm_d = _normalize_date_str(cell)
                if norm_d and not date_val:
                    date_val = norm_d
                    continue
                cleaned = cell.replace(",", "").strip()
                if re.match(r"^\d{1,3}(?:\.\d+)?$", cleaned):
                    v = float(cleaned)
                    if 5.0 <= v <= 150.0:
                        num_val = v
            if date_val and date_val <= max_date and num_val is not None:
                parsed[date_val] = round(num_val, 2)

    return parsed


def _parse_vix_from_text_lines(text: str, max_date: str) -> dict[str, float]:
    """當頁面無標準 HTML table 標籤時，嘗試從文字行擷取日期與 VIX 數值。"""
    parsed: dict[str, float] = {}
    if not text:
        return parsed

    plain = re.sub(r"<[^>]+>", " ", text)
    for line in plain.splitlines():
        date_matches = re.findall(r"\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b", line)
        if not date_matches:
            continue
        norm_d = _normalize_date_str(date_matches[0])
        if not norm_d or norm_d > max_date:
            continue

        nums: list[float] = []
        for token in re.findall(r"\b\d{1,3}(?:\.\d+)?\b", line.replace(",", "")):
            # 排除日期組成數字的干擾
            if token in norm_d.split("-"):
                continue
            v = float(token)
            if 5.0 <= v <= 150.0:
                nums.append(v)
        if nums:
            parsed[norm_d] = round(nums[0], 2)

    return parsed


def fetch_taifex_tw_vix_series(max_date: str) -> dict[str, float]:
    """
    向期交所抓取台股 VIX 頁面並解析出 { 'YYYY-MM-DD': float }。
    先嘗試 HTML 表格解析，再以文字行解析作為備援；若仍無資料則印出狀態與片段。
    """
    candidate_urls = [
        "https://www.taifex.com.tw/cht/7/vix",
        "https://www.taifex.com.tw/enl/eng7/vixMinNew",
    ]

    for url in candidate_urls:
        try:
            resp = fetch_with_retry(
                url,
                headers={"Referer": "https://www.taifex.com.tw/cht/7/vix"},
                timeout=25,
                retries=3,
                backoff=2.0,
            )
            parsed = _parse_vix_from_html_tables(resp.text, max_date)
            if not parsed:
                parsed = _parse_vix_from_text_lines(resp.text, max_date)
            if parsed:
                return parsed

            ct = resp.headers.get("Content-Type", "")
            snippet = resp.text[:250].replace("\n", " ").strip()
            print(
                f"  [{url}] 未解析出台股 VIX 資料（status={resp.status_code}, "
                f"content-type={ct}）: {snippet or '<empty>'}"
            )
        except Exception as exc:
            print(f"  [{url}] 抓取台股 VIX 頁面失敗: {exc}")

    return {}


def build_tw_vix_block(
    max_date: str, fallback_block: dict | None = None
) -> tuple[dict | None, dict[str, float]]:
    """組裝 data.json 所需的 twVix 區塊，並回傳合併後的完整歷史字典。"""
    fetched: dict[str, float] = {}
    try:
        fetched = fetch_taifex_tw_vix_series(max_date)
    except Exception as e:
        print(f"  抓取台股 VIX 失敗，改以既有歷史紀錄處理: {e}")

    merged = load_and_merge_tw_vix_history(fetched)
    valid_items = [(d, v) for d, v in merged.items() if d <= max_date]

    if not valid_items:
        print("  ⚠️ 查無可用的台股 VIX 歷史或當日資料，沿用既有 twVix 區塊。")
        return fallback_block, merged

    latest_date, latest_val = valid_items[-1]
    prev_val = valid_items[-2][1] if len(valid_items) >= 2 else latest_val
    change = round(latest_val - prev_val, 2)
    change_pct = round((change / prev_val) * 100.0, 2) if prev_val else 0.0

    # 台股 VIX 區間校準為 14.0 ~ 65.0，避免高波動時分數直接卡死在 0.0
    score = vix_to_gauge_score(latest_val, low_vix=14.0, high_vix=65.0)
    status = vix_status_label(score)

    print(
        f"  台股 VIX 累積序列範圍: {valid_items[0][0]} ~ {latest_date} "
        f"（共 {len(valid_items)} 筆）"
    )

    block = {
        "date": latest_date,
        "price": round(latest_val, 2),
        "change": change,
        "changePercent": change_pct,
        "score": score,
        "status": status,
        "history": [
            {"date": d, "value": round(v, 2)} for d, v in valid_items[-90:]
        ],
    }
    return block, merged


def fetch_us_vix_block(max_date: str) -> dict:
    """抓取美股 ^VIX 並以 12.0 ~ 40.0 計算儀表板分數。"""
    end_dt = (
        datetime.strptime(max_date, "%Y-%m-%d") + timedelta(days=1)
    ).strftime("%Y-%m-%d")
    df = yf.download(
        "^VIX", start="2026-07-01", end=end_dt, progress=False, auto_adjust=False
    )
    if df is None or df.empty:
        raise RuntimeError("yfinance ^VIX 無資料")

    if isinstance(df.columns, pd.MultiIndex):
        closes = df["Close"].iloc[:, 0].dropna()
    else:
        closes = df["Close"].dropna()

    if closes.empty:
        raise RuntimeError("yfinance ^VIX 收盤價為空")

    latest_idx = closes.index[-1]
    latest_date = pd.Timestamp(latest_idx).strftime("%Y-%m-%d")
    latest_val = float(closes.iloc[-1])
    prev_val = float(closes.iloc[-2]) if len(closes) >= 2 else latest_val
    change = round(latest_val - prev_val, 2)
    change_pct = round((change / prev_val) * 100.0, 2) if prev_val else 0.0

    score = vix_to_gauge_score(latest_val, low_vix=12.0, high_vix=40.0)
    return {
        "date": latest_date,
        "price": round(latest_val, 2),
        "change": change,
        "changePercent": change_pct,
        "score": score,
        "status": vix_status_label(score),
    }


def main() -> None:
    now_tw = datetime.now(TW_TZ)
    max_date = effective_max_date(now_tw)
    print(f"基準收盤上限日期（台灣時間 14:00 判定）: {max_date}")

    existing_data: dict = {}
    if os.path.exists(DATA_FILE):
        try:
            with open(DATA_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    existing_data = loaded
        except Exception as e:
            print(f"  讀取既有 {DATA_FILE} 略過: {e}")

    tw_vix_block, _ = build_tw_vix_block(max_date, existing_data.get("twVix"))
    us_vix_block = fetch_us_vix_block(max_date)

    existing_data["updatedAt"] = now_tw.strftime("%Y-%m-%d %H:%M:%S")
    if tw_vix_block is not None:
        existing_data["twVix"] = tw_vix_block
        existing_data["dataDate"] = tw_vix_block["date"]
    else:
        existing_data["dataDate"] = us_vix_block["date"]

    existing_data["usVix"] = us_vix_block

    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(existing_data, f, ensure_ascii=False, indent=2)

    print(
        f"✅ [{now_tw.strftime('%Y-%m-%d %H:%M')}] {DATA_FILE} 已更新"
        f"（資料日期 {existing_data['dataDate']}）"
    )


if __name__ == "__main__":
    main()
