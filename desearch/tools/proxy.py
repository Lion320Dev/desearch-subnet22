import os
import threading
from contextlib import contextmanager
from typing import List, Optional

import aiohttp


_PROXY_LOCK = threading.Lock()
_PROXY_INDEX = 0
_PROXY_CACHE: Optional[List[str]] = None


def _normalize_proxy_line(line: str) -> Optional[str]:
    line = (line or "").strip()
    if not line:
        return None
    if line.startswith("http://") or line.startswith("https://"):
        return line
    # host:port:user:pass format
    parts = line.split(":")
    if len(parts) == 4:
        host, port, username, password = parts
        return f"http://{username}:{password}@{host}:{port}"
    return None


def _parse_proxy_blob(text: str) -> List[str]:
    proxies = []
    for raw in (text or "").splitlines():
        normalized = _normalize_proxy_line(raw)
        if normalized:
            proxies.append(normalized)
    return proxies


async def _fetch_proxy_list_from_url(url: str) -> List[str]:
    timeout = aiohttp.ClientTimeout(total=12)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(url) as resp:
            if resp.status != 200:
                return []
            text = await resp.text()
            return _parse_proxy_blob(text)


async def ensure_proxy_cache() -> List[str]:
    global _PROXY_CACHE
    if _PROXY_CACHE is not None:
        return _PROXY_CACHE

    # Preferred source: file path or newline-separated env.
    env_list = os.environ.get("SEARCH_PROXY_LIST", "")
    proxies = _parse_proxy_blob(env_list)

    if not proxies:
        file_path = os.environ.get("SEARCH_PROXY_FILE")
        if file_path and os.path.exists(file_path):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    proxies = _parse_proxy_blob(f.read())
            except Exception:
                proxies = []

    if not proxies:
        proxy_list_url = os.environ.get("SEARCH_PROXY_LIST_URL")
        if proxy_list_url:
            proxies = await _fetch_proxy_list_from_url(proxy_list_url)

    _PROXY_CACHE = proxies
    return proxies


async def get_next_proxy() -> Optional[str]:
    global _PROXY_INDEX
    proxies = await ensure_proxy_cache()
    if not proxies:
        return None
    with _PROXY_LOCK:
        proxy = proxies[_PROXY_INDEX % len(proxies)]
        _PROXY_INDEX += 1
    return proxy


@contextmanager
def temporary_proxy_env(proxy_url: Optional[str]):
    if not proxy_url:
        yield
        return

    old_http = os.environ.get("HTTP_PROXY")
    old_https = os.environ.get("HTTPS_PROXY")
    old_http_l = os.environ.get("http_proxy")
    old_https_l = os.environ.get("https_proxy")
    try:
        os.environ["HTTP_PROXY"] = proxy_url
        os.environ["HTTPS_PROXY"] = proxy_url
        os.environ["http_proxy"] = proxy_url
        os.environ["https_proxy"] = proxy_url
        yield
    finally:
        for key, old in (
            ("HTTP_PROXY", old_http),
            ("HTTPS_PROXY", old_https),
            ("http_proxy", old_http_l),
            ("https_proxy", old_https_l),
        ):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
