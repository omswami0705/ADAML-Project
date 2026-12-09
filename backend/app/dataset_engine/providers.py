"""Use HTTPX to normalize OpenML and optional Kaggle records and stream bounded downloads."""
import asyncio
import json
import os
import re
from itertools import zip_longest
from pathlib import Path
from typing import Protocol
from urllib.parse import quote, urljoin, urlsplit

import httpx

from ..schemas.project import ProblemType
from .discovery import words
from .schemas import Metadata


class ProviderError(ValueError):
    """A safe provider error suitable for local status and trace records."""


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


class HttpProvider:
    def __init__(self, client: httpx.AsyncClient):
        self.client = client

    async def json(self, url, **kwargs):
        for attempt in range(2):
            try:
                response = await self.client.get(url, **kwargs)
                if response.status_code in (429, 502, 503, 504) and attempt == 0:
                    await asyncio.sleep(1)
                    continue
                if response.status_code in (401, 403):
                    raise ProviderError("Provider refused access; review authentication and dataset permissions.")
                response.raise_for_status()
                return response.json()
            except httpx.TimeoutException:
                if attempt:
                    raise ProviderError("Provider request timed out.") from None
            except (httpx.HTTPError, ValueError) as error:
                if isinstance(error, ProviderError):
                    raise
                raise ProviderError("Provider request failed or returned an unexpected response.") from None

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
    base = "https://api.openml.org/api/v1/json"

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
        names = list(dict.fromkeys(q for q in queries if q))
        for query in names[:6]:
            try:
                body = await self.json(f"{self.base}/data/list/data_name/{quote(query.replace(' ', '_'), safe='')}/limit/{limit}/status/active")
            except ProviderError as error:
                if "timed out" in str(error) or "refused" in str(error):
                    if found:
                        break
                    raise
                continue
            for item in body.get("data", {}).get("dataset", []):
                candidate = self.normalize(item)
                found[candidate.dataset_id] = candidate
            if len(found) >= limit:
                break
        if not found:
            keywords = set().union(*(words(re.sub(r"[_-]+", " ", name)) for name in names))
            body = await self.json(f"{self.base}/data/list/limit/200/status/active")
            for item in body.get("data", {}).get("dataset", []):
                if keywords & words(re.sub(r"[_-]+", " ", item.get("name") or "")):
                    candidate = self.normalize(item)
                    found[candidate.dataset_id] = candidate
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
        await self.stream(f"https://api.openml.org/data/v1/download/{file_id}", destination, limit,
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
        raise ProviderError("Kaggle authentication is missing.")

    @staticmethod
    def reference(value):
        if not re.fullmatch(r"[\w-]+/[\w-]+", value, flags=re.ASCII):
            raise ProviderError("Kaggle returned an invalid dataset reference.")
        return value

    @classmethod
    def normalize(cls, item):
        ref = cls.reference(str(item.get("ref") or item.get("datasetRef") or ""))
        return Metadata(dataset_id=ref, provider="kaggle", name=item.get("title") or ref,
                        description=item.get("subtitle") or item.get("description"),
                        source_url=f"https://www.kaggle.com/datasets/{ref}",
                        license=item.get("licenseName"), file_size_bytes=number(item.get("totalBytes")))

    async def search(self, queries, limit):
        auth = self.authentication()
        pages = []
        for query in queries[:3]:
            try:
                body = await self.json(f"{self.base}/list", params={"search": query, "fileType": "csv"}, **auth)
            except ProviderError:
                if not pages:
                    raise
                break
            entries = body if isinstance(body, list) else body.get("datasets", [])
            pages.append(entries[:limit])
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
        body = await self.json(f"{self.base}/list/{ref}", **self.authentication())
        files = body if isinstance(body, list) else body.get("datasetFiles", body.get("files", []))
        names = [entry["name"] for entry in files if isinstance(entry, dict) and isinstance(entry.get("name"), str)]
        return item.model_copy(update={"files": names[:200], "file_format": "zip" if any(name.lower().endswith(".csv") for name in names) else None,
                                       "download_available": True if names else None})

    async def health(self):
        await self.json(f"{self.base}/list", params={"search": "iris"}, **self.authentication())
        return "available"

    async def download(self, item, destination, limit, progress):
        ref = self.reference(item.dataset_id)
        await self.stream(f"{self.base}/download/{ref}", destination, limit, progress,
                          lambda host: host in {"www.kaggle.com", "kaggle.com", "storage.googleapis.com"},
                          **self.authentication())
