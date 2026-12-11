"""Build deterministic queries, deduplicate provider records and extract unscored DSPM features."""
import re
from urllib.parse import urlsplit

from ..ml_engine.config import Limits
from .schemas import Compatibility, FeatureVector, Metadata, Requirements

STOP = set("a an the to using for predict whether will is of and dataset data model build from with".split())
SEARCH_STOP = STOP | set("i want would like need find me please can could help have do not no machine learning train based on a someone customer company want my their".split())
CATALOG_TERMS = (
    ({"house", "housing", "home", "property"}, {"price", "prices", "value", "housing"}, ("house_prices", "house_sales", "california_housing")),
    ({"iris", "flower", "flowers"}, {"iris", "species", "classify"}, ("iris",)),
    ({"customer", "customers", "shopper", "shoppers"}, {"cluster", "clustering", "segment", "segmentation"}, ("mall_customers", "online_retail")),
    ({"wine", "wines"}, {"wine", "wines"}, ("wine", "wine-quality-red")),
)
RELEVANCE_STOP = SEARCH_STOP | set(
    "develop developer development regression classification clustering accurately end pipeline python "
    "features feature based time day duration conditions category type model analysis prediction demand "
    "using inputs columns rows records information example sample examples system create classify predict group".split()
)
# Expand outcome terms across domains. The accompanying topic comes from each request.
CONCEPTS = (
    {"leave", "leaving", "depart", "departure", "quit", "resign", "attrition", "turnover", "churn", "retention", "cancel"},
    {"repay", "repayment", "default", "creditworthiness", "delinquency"},
    {"fraud", "fraudulent", "unauthorized", "suspicious"},
    {"failure", "breakdown", "maintenance", "fault"},
    {"price", "pricing", "cost", "value", "fare"},
    {"segment", "segmentation", "cluster", "group"},
    {"grade", "grades", "performance", "achievement"},
    {"crop", "harvest", "yield", "production"},
)

FARE_WORDS = {"fare", "price", "pricing"}
RIDE_WORDS = {"rapido", "ride", "cab", "taxi", "rideshare", "ridehailing", "uber", "lyft"}
FEATURES = (
    "semantic_similarity", "problem_type_match", "target_match", "feature_overlap",
    "domain_match", "row_count", "column_count", "missing_value_ratio", "duplicate_ratio",
    "class_balance_score", "hardware_compatibility", "dataset_size_mb",
    "metadata_completeness", "download_availability", "license_availability",
)


def words(value):
    return set(re.findall(r"[^\W_]+", (value or "").casefold())) - STOP


def topic_words(value):
    tokens = words(re.sub(r"[_-]+", " ", value or ""))
    return {token[:-1] if len(token) >= 4 and token.endswith("s") and not token.endswith(("ss", "is", "us", "ies"))
            else token for token in tokens - (RELEVANCE_STOP - {"customer"})}


def expanded(tokens):
    return tokens | set().union(*(group for group in CONCEPTS if group & tokens))


def objective(statement):
    """Keep the outcome separate from the list of input features."""
    return re.split(r"\b(?:using|based on|with features|from features|given)\b", statement, maxsplit=1, flags=re.I)[0]


def relevance_matches(meta: Metadata, requirements: Requirements):
    goal = topic_words(" ".join(filter(None, (objective(requirements.problem_statement), requirements.domain, requirements.target))))
    evidence = topic_words(" ".join(filter(None, (meta.name, meta.dataset_id.split("/")[-1], meta.description,
                                                  meta.target_column, *meta.feature_names))))
    if goal & FARE_WORDS and goal & RIDE_WORDS:
        return bool(evidence & FARE_WORDS and evidence & RIDE_WORDS)
    target = topic_words(requirements.target) - {"target", "label", "class", "outcome"}
    if target:
        anchor = goal - expanded(target)
        return bool(expanded(target) & evidence) and (not anchor or bool(anchor & evidence))
    direct = goal & evidence
    outcomes = set().union(*(group for group in CONCEPTS if group & goal))
    anchors = goal - outcomes
    if "fraud" in goal:
        return bool(anchors & evidence) and bool(expanded({"fraud"}) & topic_words(
            f"{meta.name} {meta.target_column or ''}"))
    if outcomes and anchors:
        if requirements.problem_type == "clustering" and goal & {"segment", "segmentation", "cluster"}:
            return bool(anchors & evidence) and (bool(outcomes & evidence) or bool(
                {"spending", "purchase", "transaction", "behavior", "income", "retail"} & evidence))
        return bool(anchors & evidence) and bool(outcomes & evidence)
    return not goal or bool(direct)

def queries(requirements: Requirements):
    statement = " ".join(re.findall(r"[^\W_]+", requirements.problem_statement.casefold()))
    short = " ".join(token for token in statement.split() if token not in STOP)
    topic = set(statement.split())
    aliases = [name for domain, intent, names in CATALOG_TERMS if topic & domain and topic & intent for name in names]
    churn = {"customer", "telecom"} <= topic and bool({"leave", "churn", "cancel"} & topic)
    goal = topic_words(objective(statement))
    focused = " ".join(token for token in objective(statement).split() if topic_words(token))
    fare_search = (("rapido ride fares",) if "rapido" in goal else ())
    if goal & FARE_WORDS and goal & RIDE_WORDS:
        fare_search += ("ride fare prediction", "taxi fare")
    else:
        fare_search = ()
    outcome_groups = [group for group in CONCEPTS if goal & group]
    domains = [token for token in objective(statement).split() if topic_words(token)
               and token not in set().union(*outcome_groups)]
    alternates = [" ".join([*domains[:2], term]) for group in outcome_groups
                  for term in sorted(group - goal, key=lambda word: (word not in {"attrition", "turnover", "default", "churn", "fraud", "failure"}, word)) if domains]
    candidates = [
        *fare_search,
        *(("Telco-Customer-Churn", "churn") if churn else ()),
        *(aliases if not (requirements.domain and requirements.target) else []),
        " ".join(filter(None, (requirements.domain, requirements.target, requirements.geography))),
        " ".join((focused or short).split()[:5]),
        *alternates[:3],
        requirements.domain or requirements.target or requirements.characteristics or " ".join(requirements.expected_features[:2]),
        *[token for token in objective(statement).split() if topic_words(token) and len(token) > 2],
    ]
    return list(dict.fromkeys(query.strip().casefold()[:120] for query in candidates if query.strip()))[:6] or ["tabular"]


def canonical(url):
    parsed = urlsplit(url or "")
    return (parsed.hostname.removeprefix("www."), parsed.path.rstrip("/")) if parsed.hostname else None


def equivalence(left: Metadata, right: Metadata):
    if (left.provider, left.dataset_id) == (right.provider, right.dataset_id):
        return True
    url = canonical(left.source_url)
    if url and url == canonical(right.source_url):
        return True
    return (
        (left.provider != right.provider or left.provider == "openml") and words(left.name) == words(right.name) and bool(words(left.name))
        and left.row_count is not None and left.column_count is not None
        and (left.row_count, left.column_count) == (right.row_count, right.column_count)
        and bool(left.feature_names) and left.feature_names == right.feature_names
    )


def assess(meta: Metadata, requirements: Requirements, limits: Limits):
    errors, matches, missing, notes = [], [], [], []
    if meta.file_format and meta.file_format.lower() not in {"csv", "arff", "zip"}:
        errors.append("Unsupported tabular file format.")
    if meta.download_available is False:
        errors.append("Provider reports that acquisition is unavailable.")
    if meta.row_count is not None and not 12 <= meta.row_count <= limits.max_rows:
        errors.append("Row count falls outside the ML engine limits.")
    if meta.column_count is not None and meta.column_count > limits.max_columns:
        errors.append("Column count exceeds the configured limit.")
    if meta.file_size_bytes is not None and meta.file_size_bytes > limits.max_file_mb * 1024**2:
        errors.append("Reported file size exceeds the acquisition limit.")
    if requirements.problem_type and meta.supported_problem_types:
        if requirements.problem_type in meta.supported_problem_types:
            matches.append("Problem type matches provider metadata.")
        else:
            notes.append("Provider task differs; confirm a suitable target before training.")
    if requirements.target and words(requirements.target) == words(meta.target_column):
        matches.append("Target matches the requested target.")
    elif requirements.target and meta.target_column:
        notes.append("Provider target differs; review the available columns.")
    for key in ("license", "row_count", "column_count", "file_format", "download_available"):
        if getattr(meta, key) is None:
            missing.append(key)
    if requirements.problem_type and not meta.supported_problem_types:
        missing.append("supported_problem_types")
    if requirements.target and not meta.target_column:
        missing.append("target_column")
    keywords = words(" ".join((requirements.problem_statement, requirements.domain, requirements.geography,
                                requirements.characteristics, requirements.target or "", *requirements.expected_features)))
    overlap = sorted(keywords & words(f"{meta.name} {meta.description or ''}"))
    if overlap:
        matches.append("Matching keywords: " + ", ".join(overlap[:12]))
    if requirements.domain and not words(requirements.domain) & words(f"{meta.domain or ''} {meta.name} {meta.description or ''}"):
        notes.append("Domain match could not be established.")
    if requirements.preferred_rows and meta.row_count is not None and meta.row_count < requirements.preferred_rows:
        notes.append("Fewer rows than preferred.")
    status = ("incompatible" if errors else "compatible" if not missing and not notes
              else "potentially_compatible" if matches or meta.file_format else "insufficient_information")
    return Compatibility(status=status, reasons=errors + notes, matches=matches, missing=missing)


def features(meta: Metadata, requirements: Requirements, limits: Limits):
    distribution = list((meta.class_distribution or {}).values())
    requested = set().union(*(words(name) for name in requirements.expected_features))
    available = set().union(*(words(name) for name in meta.feature_names))
    counts = (meta.row_count, meta.column_count, meta.file_size_bytes)
    caps = (limits.max_rows, limits.max_columns, limits.max_file_mb * 1024**2)
    hardware = (0 if any(value is not None and value > cap for value, cap in zip(counts, caps))
                else 1 if all(value is not None for value in counts) else None)
    complete = sum(value is not None for value in (
        meta.description, meta.license, meta.row_count, meta.column_count, meta.file_size_bytes,
        meta.target_column, meta.file_format, meta.download_available,
    )) / 8
    values = [
        None,
        int(requirements.problem_type in meta.supported_problem_types) if requirements.problem_type and meta.supported_problem_types else None,
        int(words(requirements.target) == words(meta.target_column)) if requirements.target and meta.target_column else None,
        len(requested & available) / len(requested) if requested and available else None,
        int(bool(words(requirements.domain) & words(meta.domain))) if requirements.domain and meta.domain else None,
        meta.row_count, meta.column_count,
        meta.missing_value_percentage / 100 if meta.missing_value_percentage is not None else None,
        meta.duplicate_percentage / 100 if meta.duplicate_percentage is not None else None,
        min(distribution) / max(distribution) if len(distribution) > 1 and max(distribution) else None,
        hardware,
        meta.file_size_bytes / 1024**2 if meta.file_size_bytes is not None else None,
        complete, int(meta.download_available) if meta.download_available is not None else None,
        int(bool(meta.license)),
    ]
    fields = [None, "supported_problem_types", "target_column", "feature_names", "domain",
              "row_count", "column_count", "missing_value_percentage", "duplicate_percentage",
              "class_distribution", None, "file_size_bytes", None, "download_available", "license"]
    return FeatureVector(names=list(FEATURES), values=values, missing=[value is None for value in values],
                         provenance=[None if value is None else meta.metadata_provenance.get(field, meta.provider)
                                     if field else "derived" for value, field in zip(values, fields)])
