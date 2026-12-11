"""Use HTTPX to normalize OpenML and optional Kaggle records and stream bounded downloads."""
import asyncio
import json
import os
import re
from contextvars import ContextVar
from dataclasses import dataclass
from time import monotonic
from itertools import zip_longest
from pathlib import Path
from typing import Protocol
from urllib.parse import quote, urljoin, urlsplit

import httpx

from ..schemas.project import ProblemType
from .discovery import topic_words
from .schemas import Metadata


class ProviderError(ValueError):
    """A safe, classified provider failure. Never stores response bodies or auth headers."""

    def __init__(self, message, code="provider_error", status=None):
        super().__init__(message)
        self.code = code
        self.status = status


@dataclass(frozen=True)
class SearchBudget:
    queries: int = 6
    pages: int = 2
    candidates: int = 24
    metadata: int = 16
    request_seconds: float = 8
    retries: int = 1
    total_seconds: float = 42


search_requests = ContextVar("dataset_search_requests", default=None)


class Provider(Protocol):
    name: str

    async def search(self, queries: list[str], limit: int) -> list[Metadata]: ...
    async def metadata(self, item: Metadata) -> Metadata: ...
    async def download(self, item: Metadata, destination: Path, limit: int, progress) -> None: ...
    async def health(self) -> str: ...


def number(value):
    try:
        parsed = float(value)
        return int(parsed) if 0 <= parsed < 10**13 else None
    except (TypeError, ValueError):
        return None


def listing_records(body):
    if isinstance(body, list):
        return body
    if isinstance(body, dict):
        data = body.get("data")
        rows = data.get("dataset") if isinstance(data, dict) else body.get("datasets")
        return rows if isinstance(rows, list) else []
    return []


class HttpProvider:
    def __init__(self, client: httpx.AsyncClient, budget=None):
        self.client = client
        self.budget = budget or SearchBudget()

    async def json(self, url, *, query=None, empty_on_412=False, **kwargs):
        error = None
        for attempt in range(self.budget.retries + 1):
            tick = monotonic()
            status = None
            result = None
            try:
                response = await self.client.get(url, timeout=self.budget.request_seconds, **kwargs)
                status = response.status_code
                if empty_on_412 and status == 412:
                    error = None
                    return {}
                if status in (401, 403):
                    code = "invalid_credentials" if status == 401 else "permission_denied"
                    raise ProviderError("Provider rejected credentials." if status == 401 else "Provider denied access.", code, status)
                if status == 429:
                    raise ProviderError("Provider rate limit exceeded.", "rate_limited", status)
                response.raise_for_status()
                result = response.json()
                if not isinstance(result, (dict, list)):
                    raise ValueError("Invalid JSON shape")
                error = None
                return result
            except ProviderError as failure:
                error = failure
            except httpx.TimeoutException:
                error = ProviderError("Provider request timed out.", "timeout")
            except httpx.RequestError:
                error = ProviderError("Provider network request failed.", "network_failure")
            except httpx.HTTPStatusError:
                error = ProviderError("Provider returned an HTTP error.", "http_error", status)
            except ValueError:
                error = ProviderError("Provider did not return valid API JSON.", "invalid_response", status)
            finally:
                records = search_requests.get()
                if records is not None:
                    listing = listing_records(result) if query is not None else []
                    records.append({"provider": self.name, "query": query, "endpoint": urlsplit(url).path,
                                    "parameters": kwargs.get("params", {}), "http_status": status, "attempt": attempt + 1,
                                    "seconds": round(monotonic() - tick, 3), "error": error.code if error else None,
                                    "count": len(listing) if query is not None else None,
                                    "result_ids": [str(row.get("did") or row.get("ref") or row.get("refNullable") or row.get("datasetRef"))
                                                   for row in listing[:200] if isinstance(row, dict)]})
            if attempt == self.budget.retries or (error.code not in {"timeout", "network_failure", "rate_limited"} and status not in {502, 503, 504}):
                raise error from None
            retry_after = number(response.headers.get("Retry-After")) if error.code == "rate_limited" else None
            if retry_after is not None and retry_after > self.budget.request_seconds:
                raise error from None
            await asyncio.sleep(retry_after if retry_after is not None else min(2, .5 * 2**attempt))

    async def stream(self, url, destination, limit, progress, allowed, **kwargs):
        total = 0
        try:
            for _ in range(4):
                parsed = urlsplit(url)
                if parsed.scheme != "https" or parsed.username or parsed.password or parsed.port not in (None, 443) or not allowed(parsed.hostname or ""):
                    raise ProviderError("Provider download destination is invalid.")
                async with self.client.stream("GET", url, **kwargs) as response:
                    if response.is_redirect:
                        location = response.headers.get("location")
                        if not location:
                            raise ProviderError("Provider redirect has no destination.")
                        url = urljoin(url, location)
                        kwargs = {}
                        continue
                    if response.status_code in {401, 403, 429}:
                        code = {401: "invalid_credentials", 403: "permission_denied", 429: "rate_limited"}[response.status_code]
                        message = "Download requires provider permission or accepted dataset terms." if response.status_code in {401, 403} else "Provider rate limit exceeded."
                        raise ProviderError(message, code, response.status_code)
                    response.raise_for_status()
                    length = number(response.headers.get("content-length")) if not response.headers.get("content-encoding") else None
                    if length is not None and length > limit:
                        raise ProviderError("Download exceeds the size limit.")
                    reported = 0
                    with destination.open("xb") as stream:
                        async for block in response.aiter_bytes():
                            total += len(block)
                            if total > limit:
                                raise ProviderError("Download exceeds the size limit.")
                            stream.write(block)
                            if total - reported >= 1024**2:
                                progress(total, length)
                                reported = total
                    if not total:
                        raise ProviderError("Provider returned an empty download.")
                    progress(total, length)
                    return
        except httpx.HTTPError:
            raise ProviderError("Download failed or provider access was refused.") from None
        raise ProviderError("Download exceeded the redirect limit.")


class OpenML(HttpProvider):
    name = "openml"
    base = "https://www.openml.org/api/v1/json"
    cache = None

    @staticmethod
    def normalize(item):
        quality = item.get("quality") or []
        values = {q["name"]: number(q.get("value")) for q in quality if isinstance(q, dict) and "name" in q}
        identifier = str(item.get("did") or item.get("id") or "")
        if not identifier.isascii() or not identifier.isdecimal():
            raise ProviderError("OpenML returned an invalid dataset identifier.")
        classes = values.get("NumberOfClasses")
        supported = [ProblemType.CLUSTERING]
        if classes == 2:
            supported.append(ProblemType.BINARY)
        elif classes and classes > 2:
            supported.append(ProblemType.MULTICLASS)
        elif classes == 0 and item.get("default_target_attribute"):
            supported.append(ProblemType.REGRESSION)
        rows, columns = values.get("NumberOfInstances"), values.get("NumberOfFeatures")
        missing = values.get("NumberOfMissingValues")
        ratio = 100 * missing / (rows * columns) if rows and columns and missing is not None and missing <= rows * columns else None
        target = item.get("default_target_attribute")
        return Metadata(dataset_id=identifier, provider="openml", name=str(item.get("name") or identifier),
            description=item.get("description"), source_url=f"https://www.openml.org/d/{identifier}",
            license=item.get("licence") or item.get("license"), file_format=(item.get("format") or "").lower() or None,
            row_count=rows, column_count=columns, target_column=target if target and "," not in target else None,
            class_count=classes, supported_problem_types=supported, missing_value_percentage=ratio,
            numerical_feature_count=values.get("NumberOfNumericFeatures"),
            categorical_feature_count=values.get("NumberOfSymbolicFeatures"),
            download_available=True if str(item.get("file_id", "")).isdigit() else None,
            metadata_provenance=dict.fromkeys(
                ["row_count", "column_count", "missing_value_percentage", "class_count"], "openml_reported"
            ))

    async def search(self, queries, limit):
        found = {}
        tokens = [topic_words(query) for query in queries]
        for query in queries[:self.budget.queries]:
            name = quote(query.replace(" ", "_"), safe="")
            try:
                body = await self.json(f"{self.base}/data/list/data_name/{name}/limit/{limit}/status/active",
                                       query=query, empty_on_412=True)
            except ProviderError:
                if not found:
                    raise
                break
            for item in listing_records(body):
                candidate = self.normalize(item)
                found[candidate.dataset_id] = candidate
            if len(found) >= limit:
                return list(found.values())[:limit]

        # Pages persist independently across prompts. Search metadata only; acquisition requires selection.
        cursor = self.cache.get("openml_catalog_cursor", "active") if self.cache else None
        offset = cursor["offset"] if cursor else 0
        pages = self.cache.list("openml_catalog", limit=16) if self.cache else []
        cached_matches = sum(any(goal & topic_words(item.get("name")) for goal in tokens)
                             for page in pages for item in page)
        if cached_matches < limit:
            for _ in range(self.budget.pages):
                try:
                    body = await self.json(f"{self.base}/data/list/limit/200/offset/{offset}/status/active", empty_on_412=True)
                except ProviderError:
                    if not found and not pages:
                        raise
                    break
                page = listing_records(body)
                if not page:
                    offset = 0
                    break
                pages.append(page)
                if self.cache:
                    self.cache.put("openml_catalog", offset, page)
                offset += len(page)
            if self.cache:
                self.cache.put("openml_catalog_cursor", "active", {"offset": offset})
        matches = {}
        for page in pages:
            for item in page:
                terms = topic_words(" ".join(str(item.get(field) or "") for field in (
                    "name", "description", "tag", "default_target_attribute")))
                score = max((len(goal & terms) / max(1, len(goal)) for goal in tokens), default=0)
                if score:
                    candidate = self.normalize(item)
                    matches[candidate.dataset_id] = (score, candidate)
        for _, candidate in sorted(matches.values(), key=lambda match: match[0], reverse=True):
            found.setdefault(candidate.dataset_id, candidate)
        return list(found.values())[:limit]

    async def metadata(self, item):
        body = await self.json(f"{self.base}/data/{item.dataset_id}")
        details = body["data_set_description"]
        fresh = self.normalize(details)
        update = fresh.model_dump(exclude_none=True, exclude={"supported_problem_types", "feature_names", "files", "metadata_provenance"})
        try:
            body = await self.json(f"{self.base}/data/features/{item.dataset_id}")
            update["feature_names"] = [feature["name"] for feature in body["data_features"]["feature"]][:500]
        except (ProviderError, KeyError, TypeError):
            pass
        return item.model_copy(update=update)

    async def health(self):
        await self.json(f"{self.base}/data/list/limit/1/status/active")
        return "available"

    async def download(self, item, destination, limit, progress):
        details = (await self.json(f"{self.base}/data/{item.dataset_id}"))["data_set_description"]
        file_id = str(details.get("file_id", ""))
        if not file_id.isascii() or not file_id.isdecimal():
            raise ProviderError("OpenML did not provide a downloadable file.")
        await self.stream(f"https://www.openml.org/data/v1/download/{file_id}", destination, limit,
                          progress, lambda host: host in {"www.openml.org", "openml.org", "api.openml.org"})


class Kaggle(HttpProvider):
    name = "kaggle"
    base = "https://www.kaggle.com/api/v1/datasets"

    @staticmethod
    def authentication():
        token = os.environ.get("KAGGLE_API_TOKEN")
        directory = Path(os.environ.get("KAGGLE_CONFIG_DIR", str(Path.home() / ".kaggle")))
        token_path = directory / "access_token"
        if not token and token_path.is_file():
            try:
                token = token_path.read_text(encoding="utf-8").strip()
            except OSError:
                raise ProviderError("Kaggle token file could not be read.") from None
        if token:
            return {"headers": {"Authorization": f"Bearer {token}"}}
        user, key = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
        config = directory / "kaggle.json"
        if not (user and key) and config.is_file():
            try:
                credentials = json.loads(config.read_text(encoding="utf-8"))
                user, key = credentials.get("username"), credentials.get("key")
            except (OSError, ValueError, AttributeError):
                raise ProviderError("Kaggle credential configuration could not be read.") from None
        if user and key:
            return {"auth": (str(user), str(key))}
        raise ProviderError("Kaggle credentials missing. Set KAGGLE_API_TOKEN or create ~/.kaggle/access_token; legacy kaggle.json is also supported.", "credentials_missing")

    def public_auth(self):
        try:
            return self.authentication()
        except ProviderError as error:
            if error.code == "credentials_missing":
                return {}
            raise

    @staticmethod
    def reference(value):
        if not re.fullmatch(r"[\w-]+/[\w-]+", value, flags=re.ASCII):
            raise ProviderError("Kaggle returned an invalid dataset reference.")
        return value

    @classmethod
    def normalize(cls, item):
        ref = cls.reference(str(item.get("ref") or item.get("refNullable") or item.get("datasetRef") or ""))
        return Metadata(dataset_id=ref, provider="kaggle", name=item.get("title") or item.get("titleNullable") or ref,
                        description=item.get("subtitle") or item.get("subtitleNullable") or item.get("description"),
                        source_url=f"https://www.kaggle.com/datasets/{ref}",
                        license=item.get("licenseName"), file_size_bytes=number(item.get("totalBytes")))

    async def search(self, queries, limit):
        auth = self.public_auth()
        pages = []
        active = list(dict.fromkeys(queries))[:self.budget.queries]
        for page in range(1, self.budget.pages + 1):
            next_page = []
            for query in active:
                try:
                    body = await self.json(f"{self.base}/list", params={"search": query, "fileType": "csv", "page": page},
                                           query=query, **auth)
                except ProviderError as error:
                    if error.code == "invalid_credentials" and not auth:
                        self.authentication()
                    if not pages:
                        raise
                    break
                entries = body if isinstance(body, list) else body.get("datasets")
                if not isinstance(entries, list):
                    raise ProviderError("Kaggle list response is invalid.", "invalid_response")
                if entries:
                    pages.append(entries[:limit])
                if len(entries) >= 20:
                    next_page.append(query)
            if not next_page:
                break
            active = next_page
        found = {}
        for row in zip_longest(*pages):
            for entry in row:
                if entry is not None:
                    item = self.normalize(entry)
                    found.setdefault(item.dataset_id, item)
                    if len(found) >= limit:
                        return list(found.values())
        return list(found.values())

    async def metadata(self, item):
        ref = self.reference(item.dataset_id)
        body = await self.json(f"{self.base}/list/{ref}", **self.public_auth())
        files = body if isinstance(body, list) else body.get("datasetFiles", body.get("files", []))
        names = [entry["name"] for entry in files if isinstance(entry, dict) and isinstance(entry.get("name"), str)]
        return item.model_copy(update={"files": names[:200], "file_format": "zip" if any(name.lower().endswith(".csv") for name in names) else None,
                                       "download_available": True if names else None})

    async def health(self):
        await self.json(f"{self.base}/list", params={"search": "iris"}, **self.public_auth())
        return "available"

    async def download(self, item, destination, limit, progress):
        ref = self.reference(item.dataset_id)
        await self.stream(f"{self.base}/download/{ref}", destination, limit, progress,
                          lambda host: host in {"www.kaggle.com", "kaggle.com", "storage.googleapis.com"},
                          **self.public_auth())
