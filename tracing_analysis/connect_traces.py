import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
import requests
import logging

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class Settings:
    public_key: str
    secret_key: str

public_key = (os.environ.get("LANGFUSE_PUBLIC_KEY") or "").strip()
secret_key = (os.environ.get("LANGFUSE_SECRET_KEY") or "").strip()
base_url = (os.environ.get("LANGFUSE_BASE_URL")).strip().rstrip("/")



FIELD_GROUPS = ("core", "basic", "time", "io", "metadata", "model", "usage", "prompt", "metrics", "trace_context")
OBSERVATION_TYPES = ("GENERATION", "SPAN", "EVENT", "AGENT", "TOOL", "CHAIN", "RETRIEVER",
                     "EVALUATOR", "EMBEDDING", "GUARDRAIL")
LEVELS = ("DEBUG", "DEFAULT", "WARNING", "ERROR")
MAX_PAGE_SIZE = 1000          # the API's own maximum
TIMEOUT_SECONDS = 30

@dataclass
class FetchResult:
    rows: list = field(default_factory=list)
    truncated: bool = False        # True when max_rows stopped the download while more rows existed

@dataclass(frozen=True)
class ObservationQuery:
    """What to fetch. Dates and a row limit are required, so a query can never mean 'everything'."""
    from_time: datetime
    to_time: datetime
    max_rows: int = 1000                       # the most rows to download in total
    fields: tuple = ("core", "basic")          # which groups of data come back; core is always added
    type: str | None = None                    # e.g. "GENERATION" or "TOOL"
    name: str | None = None                    # exact observation name
    level: str | None = None                   # DEBUG / DEFAULT / WARNING / ERROR
    trace_id: str | None = None
    environment: str | None = None
    is_root: bool | None = None                # True: only each trace's top-level observation
    page_size: int = 100

    def validate(self): #fields are validated if they have expected value
        for moment in (self.from_time, self.to_time):
            if moment.tzinfo is None:
                raise "Dates must carry a timezone (use UTC)."
        if self.from_time >= self.to_time:
            raise "from_time must be earlier than to_time."
        if self.max_rows < 1:
            raise "max_rows must be at least 1."
        if not 1 <= self.page_size <= MAX_PAGE_SIZE:
            raise f"page_size must be between 1 and {MAX_PAGE_SIZE}."
        bad = [f for f in self.fields if f not in FIELD_GROUPS]
        if bad:
            raise f"Unknown field group(s) {bad}. Choose from {list(FIELD_GROUPS)}."
        if self.type is not None and self.type not in OBSERVATION_TYPES:
            raise f"Unknown type {self.type!r}. Choose from {list(OBSERVATION_TYPES)}."
        if self.level is not None and self.level not in LEVELS:
            raise f"Unknown level {self.level!r}. Choose from {list(LEVELS)}."

    def to_params(self, limit):
        fields = ["core"] + [f for f in self.fields if f != "core"]       # core is always returned
        params = {
            "fields": ",".join(dict.fromkeys(fields)),
            "fromStartTime": self.from_time.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "toStartTime": self.to_time.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "limit": limit,
        }
        for key, value in (("type", self.type), ("name", self.name), ("level", self.level),
                           ("traceId", self.trace_id), ("environment", self.environment)):
            if value is not None:
                params[key] = value
        if self.is_root is not None:
            params["isRootObservation"] = "true" if self.is_root else "false"
        return params


def fetch_observations(query: ObservationQuery, http_get=None) -> FetchResult:
    """Download observation rows, following the cursor until the data or max_rows runs out.

    http_get is a parameter only so tests can supply a fake; real use leaves it alone.
    """
    if not public_key or not secret_key or not base_url:
        raise "Setting is missing - LANGFUSE_PUBLIC_KEY or LANGFUSE_SECRET_KEY or LANGFUSE_BASE_URL."
    query.validate()
    http_get = http_get or requests.get          # looked up per call, so tests can replace requests.get
    url = f"{base_url}/api/public/v2/observations"
    result = FetchResult()
    cursor = None
    while len(result.rows) < query.max_rows:
        params = query.to_params(limit=min(query.page_size, query.max_rows - len(result.rows)))
        if cursor:
            params["cursor"] = cursor
        response = http_get(url, params=params, auth=(public_key, secret_key), timeout=TIMEOUT_SECONDS)
        if response.status_code == 401:
            raise "401 Unauthorized: wrong keys, or keys from another region/project (base URL is {base_url})."
        if response.status_code == 429:
            raise "429 Too many requests: wait a little and retry."
        if response.status_code >= 400:
            raise f"{response.status_code} from Langfuse:"
        body = response.json()
        result.rows.extend(body.get("data", []))
        cursor = (body.get("meta") or {}).get("cursor")
        if not cursor:
            return result
    result.truncated = bool(cursor)       # stopped by max_rows with more still available
    return result

