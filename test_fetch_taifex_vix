import time
import requests


def test_fetch_taifex_vix(
    url: str = "https://www.taifex.com.tw/cht/7/getVixData",
    params: dict | None = None,
    timeout: int = 25,
    retries: int = 3,
    backoff: float = 2.0,
) -> None:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Referer": "https://www.taifex.com.tw/cht/7/vix",
    }

    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(
                url, params=params, headers=headers, timeout=timeout
            )
            print(f"URL: {resp.url}")
            print(f"Status: {resp.status_code}")
            print(f"Content-Type: {resp.headers.get('Content-Type', '')}")
            print("-" * 50)
            print(resp.text[:600])
            print("-" * 50)
            return
        except Exception as exc:
            print(f"[Attempt {attempt}/{retries}] 請求失敗: {exc}")
            if attempt < retries:
                time.sleep(backoff * attempt)


if __name__ == "__main__":
    test_fetch_taifex_vix()
