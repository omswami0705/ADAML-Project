"""Generate curated scenario variants and collect real, bounded provider metadata for DSPM."""
import asyncio
import hashlib
import random
from collections import Counter
from pathlib import Path

import httpx

from ..dataset_engine.discovery import assess, queries, words
from ..dataset_engine.providers import Kaggle, OpenML, ProviderError
from ..dataset_engine.schemas import Metadata, Requirements
from ..dataset_engine.storage import Cache
from ..ml_engine.config import Limits
from ..schemas.project import ProblemType
from .schemas import CatalogRecord, Pair, Problem, utc

# Each family groups related requirements so similar scenarios never cross split boundaries.
FAMILIES = (
    ("customer_churn", "telecommunications", "BINARY", "tenure, monthly charges, contract type, support tickets", "cancel service|switch carrier|leave prepaid plan|drop broadband|decline contract renewal"),
    ("credit_decisions", "banking", "BINARY", "loan amount, income, payment history, debt ratio", "default within one year|miss mortgage payment|repay personal loan|enter collections|become delinquent"),
    ("care_followup", "healthcare", "BINARY", "age, visits, diagnosis category, length of stay", "return to hospital|miss follow-up|need urgent care|attend screening|complete follow-up"),
    ("academic_retention", "education", "BINARY", "attendance, grades, course load, study hours", "drop a course|complete online class|return next semester|pass an exam|graduate on time"),
    ("manufacturing_fault", "manufacturing", "BINARY", "temperature, vibration, pressure, run time", "fail quality inspection|develop bearing fault|overheat|require shutdown|need maintenance"),
    ("campaign_response", "marketing", "BINARY", "campaign channel, tenure, prior purchases, visit frequency", "respond to campaign|redeem coupon|click offer|convert trial|renew subscription"),
    ("crop_categories", "agriculture", "MULTICLASS", "soil moisture, rainfall, temperature, nutrients", "crop type|soil suitability category|irrigation priority band|yield quality grade|field condition"),
    ("mobility_categories", "transportation", "MULTICLASS", "distance, travel time, trip origin, cost", "travel mode|trip purpose|traffic severity|delivery route type|fleet incident category"),
    ("support_categories", "retail", "MULTICLASS", "basket size, purchase frequency, return count, product category", "return reason category|customer service priority|purchase channel|product category|fulfillment status"),
    ("insurance_claim_categories", "insurance", "MULTICLASS", "claim amount, policy tenure, incident type, coverage", "claim type|claim priority|repair severity|coverage category|resolution route"),
    ("environment_classes", "environmental monitoring", "MULTICLASS", "humidity, temperature, particulate matter, wind speed", "air quality band|land use category|water quality class|weather regime|monitoring alert level"),
    ("housing_prices", "real estate", "REGRESSION", "floor area, bedrooms, location, building age", "sale price|monthly rent|property tax estimate|renovation cost|market valuation"),
    ("production_output", "manufacturing", "REGRESSION", "line speed, shift, temperature, material grade", "units produced|energy per unit|scrap weight|process duration|equipment downtime"),
    ("finance_amounts", "finance", "REGRESSION", "cash flow, revenue, expenses, interest rate", "monthly expenditure|annual revenue|account balance|net operating income|borrowing cost"),
    ("farm_yields", "agriculture", "REGRESSION", "rainfall, fertilizer, land area, soil moisture", "crop yield|seed requirement|irrigation volume|farm income|soil nutrient concentration"),
    ("travel_costs", "transportation", "REGRESSION", "distance, duration, occupancy, vehicle type", "trip fare|fuel consumption|delivery time|vehicle maintenance cost|shipment weight"),
    ("insurance_costs", "insurance", "REGRESSION", "policy type, deductible, claim history, age", "claim amount|annual premium|repair cost|settlement amount|loss severity"),
    ("retail_segments", "retail", "CLUSTERING", "purchase frequency, basket value, spend, return count", "shopping patterns|store visit profiles|product basket groups|seasonal purchase segments|loyalty behavior"),
    ("staff_patterns", "human resources", "CLUSTERING", "tenure, training hours, department, job level", "training participation|career stage groups|skills development profiles|shift participation|role tenure segments"),
    ("monitoring_groups", "environmental monitoring", "CLUSTERING", "temperature, humidity, pollution, rainfall", "station profiles|water monitoring locations|seasonal pollution patterns|microclimate regimes|rainfall station groups"),
)


def problems():
    result = []
    for family, domain, kind, columns, outcomes in FAMILIES:
        task = ProblemType[kind]
        for outcome in outcomes.split("|"):
            verb = {"BINARY": "Predict whether an observation will", "MULTICLASS": "Classify observations by",
                    "REGRESSION": "Estimate the numeric value of", "CLUSTERING": "Group observations by"}[kind]
            title = outcome.capitalize()
            description = f"{verb} {outcome} for {domain} analysis using tabular records with {columns}."
            result.append(Problem(
                problem_id=f"PROB_{len(result)+1:03}", problem_family_id=family, title=title,
                requirements=Requirements(problem_statement=description, problem_type=task, domain=domain,
                    target=outcome if kind != "CLUSTERING" else None, expected_features=columns.split(", "), preferred_rows=1000),
                target_description=outcome if kind != "CLUSTERING" else None, minimum_rows=100,
            ))
    return result


def dataset_key(meta: Metadata):
    return f"{meta.provider}:{meta.dataset_id}"


def duplicate_group(meta: Metadata):
    # Conservative possible duplicate link for evaluation. It does not prove equivalence.
    normalized = " ".join(sorted(words(meta.name)))
    if normalized:
        return hashlib.sha256(normalized.encode()).hexdigest()[:16]
    return dataset_key(meta)


def record(meta: Metadata, retrieved_at: str):
    aliases = {"dataset_id": "did/id/ref", "row_count": "NumberOfInstances",
               "column_count": "NumberOfFeatures", "target_column": "default_target_attribute",
               "numerical_feature_count": "NumberOfNumericFeatures", "categorical_feature_count": "NumberOfSymbolicFeatures",
               "missing_value_percentage": "NumberOfMissingValues / (NumberOfInstances × NumberOfFeatures)",
               "class_count": "NumberOfClasses", "feature_names": "data_features.feature.name",
               "license": "licence/licenseName", "file_size_bytes": "totalBytes",
               "supported_problem_types": "NumberOfClasses and target metadata",
               "download_available": "file_id/datasetFiles", "name": "name/title",
               "description": "description/subtitle", "source_url": "provider canonical link"}
    return CatalogRecord(metadata=meta, retrieved_at=retrieved_at, duplicate_group=duplicate_group(meta),
        evidence={key: {"source": meta.provider, "retrieved_at": retrieved_at,
                        "source_field": aliases.get(key, key),
                        "status": "unavailable" if value is None or value == [] else
                                  "estimated" if key in {"supported_problem_types", "missing_value_percentage", "download_available"} else "provider_reported"}
                  for key, value in meta.model_dump(mode="json", exclude={"metadata_provenance"}).items()})


async def collect(root: Path, limit=180, enrich=60, refresh=False, client=None):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if client is None:
        async with httpx.AsyncClient(timeout=15, follow_redirects=False) as owned:
            return await collect(root, limit, enrich, refresh, owned)
    cache = Cache(root / "collection.sqlite3", 86400)
    openml = OpenML(client)
    records = {}
    status = {}

    def eligible(meta):
        name = meta.name.casefold()
        return (meta.file_format in {"arff", "csv"} and (meta.column_count is None or 2 <= meta.column_count <= 150)
                and (meta.row_count is None or meta.row_count >= 12)
                and not any(term in name for term in ("mnist", "cifar", "image", "pixels", "text classification")))

    for offset in range(0, 1500, 150):
        if len(records) >= limit:
            break
        key = str(offset)
        data = cache.get("page", key, fresh=True) if not refresh else None
        try:
            if data is None:
                body = await openml.json(f"{openml.base}/data/list/limit/150/offset/{offset}/status/active")
                data = {"timestamp": utc(), "records": body.get("data", {}).get("dataset", [])}
                cache.put("page", key, data)
            if not data["records"]:
                break
            for item in data["records"]:
                meta = openml.normalize(item)
                if eligible(meta):
                    records.setdefault(dataset_key(meta), record(meta, data["timestamp"]))
                if len(records) >= limit:
                    break
            status["openml"] = "catalog available"
        except (ProviderError, TypeError, ValueError, KeyError) as error:
            status["openml"] = f"catalog incomplete ({type(error).__name__})"
            break

    # Enrich a bounded sample concurrently, prioritizing descriptive names over autogenerated datasets.
    selected = sorted(records, key=lambda key: (records[key].metadata.name.isdigit(),
                       -len(words(records[key].metadata.name)), key))[:enrich]
    slots = asyncio.Semaphore(4)
    async def expand(key):
        if not refresh and (cached := cache.get("detail", key, fresh=True)):
            return key, CatalogRecord.model_validate(cached)
        async with slots:
            try:
                original = records[key]
                item = await openml.metadata(original.metadata)
                enriched = record(item, utc())
                for name, evidence in original.evidence.items():
                    if getattr(original.metadata, name) == getattr(item, name):
                        enriched.evidence[name] = evidence
                cache.put("detail", key, enriched.model_dump(mode="json"))
                return key, enriched
            except (ProviderError, ValueError, TypeError, KeyError):
                return key, records[key]
    records.update(await asyncio.gather(*(expand(key) for key in selected)))

    try:
        kaggle = Kaggle(client)
        Kaggle.authentication()
        cached = cache.get("catalog", "kaggle", fresh=True) if not refresh else None
        if cached is None:
            results = await kaggle.search(["tabular", "customer churn", "house prices"], min(20, limit))
            cached = {"records": [record(item, utc()).model_dump(mode="json") for item in results]}
            cache.put("catalog", "kaggle", cached)
        for row in cached["records"]:
            item = CatalogRecord.model_validate(row)
            records.setdefault(dataset_key(item.metadata), item)
        status["kaggle"] = "catalog available"
    except (ProviderError, ValueError, TypeError, KeyError) as error:
        status["kaggle"] = str(error) if isinstance(error, ProviderError) else "catalog unavailable"
    return list(records.values()), {"providers": status, "count_by_provider": dict(Counter(row.metadata.provider for row in records.values())),
                                    "enrichment_requested": len(selected), "with_description": sum(bool(row.metadata.description) for row in records.values())}


def pair_records(items, catalog, per_problem=10, seed=42):
    result = []
    for problem in items:
        requirements = problem.requirements
        query = queries(requirements)[0]
        tokens = words(f"{query} {requirements.problem_statement}")
        buckets = {"relevant": [], "partial": [], "hard_negative": [], "unrelated": []}
        for row in catalog:
            meta = row.metadata
            overlap = len(tokens & words(f"{meta.name} {meta.description or ''}"))
            task = requirements.problem_type in meta.supported_problem_types
            category = ("relevant" if overlap and task else "partial" if overlap else
                        "hard_negative" if task else "unrelated")
            buckets[category].append((overlap, dataset_key(meta), row))
        rng = random.Random(f"{seed}:{problem.problem_id}")
        for category, group in buckets.items():
            rng.shuffle(group)
            if category in {"relevant", "partial"}:
                group.sort(key=lambda item: item[0], reverse=True)
        # Give each available category a chance before filling remaining slots.
        order = ("relevant", "partial", "hard_negative", "unrelated", "relevant")
        chosen = []
        seen = set()
        while len(chosen) < per_problem and any(buckets.values()):
            for category in order:
                if not buckets[category] or len(chosen) == per_problem:
                    continue
                _, key, row = buckets[category].pop(0)
                if row.duplicate_group in seen:
                    continue
                seen.add(row.duplicate_group)
                chosen.append((category, key, row))
        for category, key, row in chosen:
            digest = hashlib.sha256(f"{problem.problem_id}|{key}".encode()).hexdigest()[:16]
            result.append(Pair(pair_id=f"PAIR_{digest}", problem_id=problem.problem_id, dataset_id=key,
                provider=row.metadata.provider, method="catalog_keyword_task_and_seeded_diversity",
                search_query=query, category=category, generated_at=utc()))
    return result
