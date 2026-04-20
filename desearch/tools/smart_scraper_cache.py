import hashlib
import json
import os
from datetime import datetime
from threading import Lock
from typing import Any, Dict, List, Optional


def _normalize_date_to_day(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    try:
        if "T" in value:
            return value.split("T", 1)[0]
        return datetime.fromisoformat(value).date().isoformat()
    except Exception:
        return value[:10]


def build_smart_cache_key(
    prompt: str,
    tools: List[str],
    start_date: Optional[str],
    end_date: Optional[str],
    date_filter_type: Optional[str],
    language: Optional[str],
    region: Optional[str],
) -> str:
    payload = {
        "prompt": (prompt or "").strip(),
        "tools": sorted(tools or []),
        "start_date_day": _normalize_date_to_day(start_date),
        "end_date_day": _normalize_date_to_day(end_date),
        "date_filter_type": date_filter_type,
        "language": language,
        "region": region,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class SmartScraperCache:
    def __init__(self, cache_path: Optional[str] = None, max_entries: int = 2000):
        default_path = os.path.join(
            os.getcwd(), ".cache", "smart_scraper_prompt_cache.json"
        )
        self.cache_path = cache_path or os.environ.get("SMART_SCRAPER_CACHE_PATH") or default_path
        self.max_entries = max_entries
        self._lock = Lock()
        self._data: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        if not os.path.exists(self.cache_path):
            self._data = {}
            return
        try:
            with open(self.cache_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            self._data = loaded if isinstance(loaded, dict) else {}
        except Exception:
            self._data = {}

    def _persist(self) -> None:
        tmp_path = f"{self.cache_path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, default=str)
        os.replace(tmp_path, self.cache_path)

    def get_entry(self, key: str) -> Optional[Dict[str, Any]]:
        """Return cached completion and optional tool stream payloads (JSON event dicts)."""
        with self._lock:
            entry = self._data.get(key)
            if not entry:
                return None
            return {
                "completion": entry.get("completion") or "",
                "tool_payloads": entry.get("tool_payloads") or [],
                "miner_link_scores": entry.get("miner_link_scores") or {},
                "updated_at": entry.get("updated_at"),
            }

    def get(self, key: str) -> Optional[str]:
        row = self.get_entry(key)
        return row["completion"] if row else None

    def set(
        self,
        key: str,
        completion: str,
        tool_payloads: Optional[List[Dict[str, Any]]] = None,
        miner_link_scores: Optional[Dict[str, str]] = None,
    ) -> None:
        with self._lock:
            row: Dict[str, Any] = {
                "completion": completion,
                "updated_at": datetime.utcnow().isoformat() + "Z",
            }
            if tool_payloads is not None:
                row["tool_payloads"] = tool_payloads
            if miner_link_scores is not None:
                row["miner_link_scores"] = miner_link_scores
            self._data[key] = row
            if len(self._data) > self.max_entries:
                # Keep newest entries by timestamp
                sorted_items = sorted(
                    self._data.items(),
                    key=lambda kv: kv[1].get("updated_at", ""),
                    reverse=True,
                )
                self._data = dict(sorted_items[: self.max_entries])
            self._persist()
