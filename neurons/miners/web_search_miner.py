import os
import re
from urllib.parse import urlparse, urlunparse

import bittensor as bt
from desearch.protocol import WebSearchSynapse, WebSearchResult
from desearch.tools.search.serp_api_wrapper import SerpAPIWrapper


SERPAPI_API_KEY = os.environ.get("SERPAPI_API_KEY")

if not SERPAPI_API_KEY:
    raise ValueError(
        "Please set the SERPAPI_API_KEY environment variable. See here: https://github.com/Desearch-ai/subnet-22/blob/main/docs/env_variables.md"
    )


class WebSearchMiner:
    BLOCKED_DOMAINS = (
        "facebook.com",
        "instagram.com",
        "linkedin.com",
    )

    QUERY_STOPWORDS = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "too",
        "was",
        "what",
        "with",
        "without",
    }

    def __init__(self, miner: any):
        self.miner = miner
        self.serp_api_wrapper = SerpAPIWrapper(SERPAPI_API_KEY)

    def _extract_query_tokens(self, query: str) -> list[str]:
        words = re.findall(r"[a-z0-9]+", query.lower())
        return [
            word for word in words if len(word) > 2 and word not in self.QUERY_STOPWORDS
        ]

    def _normalize_url(self, raw_url: str) -> str:
        parsed = urlparse(raw_url)
        netloc = parsed.netloc.lower().lstrip("www.")
        path = parsed.path.rstrip("/")
        return urlunparse((parsed.scheme.lower(), netloc, path, "", "", ""))

    def _is_blocked_domain(self, raw_url: str) -> bool:
        host = urlparse(raw_url).netloc.lower().lstrip("www.")
        return any(host == domain or host.endswith(f".{domain}") for domain in self.BLOCKED_DOMAINS)

    def _query_overlap_score(
        self, query_tokens: list[str], title: str, snippet: str
    ) -> tuple[int, int]:
        if not query_tokens:
            return 0, 0

        text = f"{title} {snippet}".lower()
        overlap = sum(1 for token in query_tokens if token in text)
        min_overlap = 2 if len(query_tokens) >= 4 else 1
        return overlap, min_overlap

    def _filter_and_rank_results(
        self, query: str, organic_results: list[dict]
    ) -> list[dict]:
        query_tokens = self._extract_query_tokens(query)
        seen_links = set()
        filtered = []
        fallback = []

        for idx, item in enumerate(organic_results):
            link = item.get("link")
            title = item.get("title", "")
            snippet = item.get("snippet", "")

            if not link or not title or not snippet:
                continue

            try:
                normalized_link = self._normalize_url(link)
                result = WebSearchResult(**item).model_dump()
            except Exception:
                continue

            if normalized_link in seen_links:
                continue
            seen_links.add(normalized_link)

            overlap, min_overlap = self._query_overlap_score(query_tokens, title, snippet)
            score = overlap * 10 + max(0, 200 - idx)
            fallback.append((score, idx, result))

            if self._is_blocked_domain(link):
                continue

            if query_tokens and overlap < min_overlap:
                continue

            filtered.append((score, idx, result))

        ranked = filtered if filtered else fallback
        ranked.sort(key=lambda row: (-row[0], row[1]))
        return [result for _, _, result in ranked]

    async def search(self, synapse: WebSearchSynapse):
        # Extract the query from the synapse
        query = synapse.query
        start = synapse.start
        num = max(1, int(synapse.num))
        expanded_num = min(max(num * 3, num), 30)

        # Log the mock search execution
        bt.logging.info(f"Executing web search with query: {query}")

        res = await self.serp_api_wrapper.arun(
            query=query,
            start=start,
            num=expanded_num,
        )
        bt.logging.info(f"Web search raw organic results count: {len(res.get('organic_results', []))}")

        ranked_results = self._filter_and_rank_results(
            query=query,
            organic_results=res.get("organic_results", []),
        )
        results = ranked_results[:num]
        bt.logging.info(f"Web search filtered results count: {len(results)}")

        synapse.results = results

        return synapse
