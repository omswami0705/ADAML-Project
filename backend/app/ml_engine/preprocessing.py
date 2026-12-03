"""Build fold-fitted sklearn preprocessing, feature selection and optional outlier filtering."""
import numpy as np
import pandas as pd
from scipy.stats import iqr
from sklearn.base import BaseEstimator, TransformerMixin, is_classifier
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler
from sklearn.utils.metaestimators import available_if

from .config import EngineError, Preprocessing
from .data import CLASSIFICATION

DATE_PARTS = ("year", "month", "day", "weekday")
SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}


class PrepareColumns(TransformerMixin, BaseEstimator):
    """Apply explicit schema edits and fit the raw constant-column filter."""

    def __init__(self, options: Preprocessing):
        self.options = options

    def _transform(self, frame):
        data = frame.drop(columns=self.options.drop_columns).copy()
        for column in self.options.date_columns:
            dates = pd.to_datetime(data.pop(column), errors="coerce", format="mixed", utc=True)
            for part in DATE_PARTS:
                data[f"{column}__{part}"] = getattr(dates.dt, "dayofweek" if part == "weekday" else part)
        for column in data.select_dtypes(include=["object", "string", "category", "bool"]):
            values = data[column]
            data[column] = values.astype(object).map(lambda value: str(value) if pd.notna(value) else np.nan)
        return data.replace([np.inf, -np.inf], np.nan)

    def fit(self, frame, y=None):
        transformed = self._transform(frame)
        self.columns_ = [name for name in transformed if transformed[name].nunique() > 1]
        self.removed_ = [name for name in transformed if name not in self.columns_]
        if not self.columns_:
            raise EngineError("No variable features are available in this training split.")
        return self

    def transform(self, frame):
        return self._transform(frame)[self.columns_]


class IQRClipper(TransformerMixin, BaseEstimator):
    """Learn clipping fences on the current training fold."""

    def fit(self, values, y=None):
        low, high = np.quantile(values, [0.25, 0.75], axis=0)
        spread = iqr(values, axis=0)
        self.lower_ = np.where(spread > 0, low - 1.5 * spread, -np.inf)
        self.upper_ = np.where(spread > 0, high + 1.5 * spread, np.inf)
        return self

    def transform(self, values):
        return np.clip(values, self.lower_, self.upper_)


class TrainingPipeline(Pipeline):
    """Filter training rows only when explicitly requested, leaving prediction rows intact."""

    def fit(self, X, y=None, **params):
        self.__dict__.pop("label_encoder_", None)
        self.removed_outliers_ = 0
        options = self.named_steps["prepare"].options
        if options.remove_outliers:
            numeric = X.drop(columns=[*options.drop_columns, *options.date_columns]).select_dtypes(include="number")
            numeric = numeric.replace([np.inf, -np.inf], np.nan)
            low, high = numeric.quantile(0.25), numeric.quantile(0.75)
            iqr = high - low
            mask = ~((numeric.lt(low - 1.5 * iqr) | numeric.gt(high + 1.5 * iqr)) & iqr.gt(0)).any(axis=1)
            model = self.named_steps["model"]
            if mask.sum() < 8 or (
                y is not None and is_classifier(model) and len(np.unique(y[mask])) != len(np.unique(y))
            ):
                raise EngineError("Outlier removal leaves too few usable training samples.")
            self.removed_outliers_ = int((~mask).sum())
            X, y = X.loc[mask], y[mask] if y is not None else None
        return super().fit(X, y, **params)

    @available_if(lambda pipeline: hasattr(pipeline.named_steps["model"], "predict"))
    def predict(self, X, **params):
        values = super().predict(X, **params)
        encoder = getattr(self, "label_encoder_", None)
        return encoder.inverse_transform(values) if encoder is not None else values

    @property
    def classes_(self):
        encoder = getattr(self, "label_encoder_", None)
        return encoder.classes_ if encoder is not None else super().classes_


class BoundedSelectKBest(SelectKBest):
    """Cap k at the number of features present in the fitted training fold."""

    def _get_support_mask(self):
        if isinstance(self.k, int) and self.k >= len(self.scores_):
            return np.ones(len(self.scores_), dtype=bool)
        return super()._get_support_mask()

    def _check_params(self, X, y):
        if not isinstance(self.k, int) or self.k < 1:
            raise ValueError("SelectKBest requires positive k.")


def numerical_columns(frame):
    return list(frame.select_dtypes(include="number").columns)


def validate_columns(frame, options):
    requested = set(options.drop_columns) | set(options.date_columns) | set(options.ordinal_categories)
    if requested.difference(frame.columns):
        raise EngineError("Preprocessing refers to missing input columns.")
    if (set(options.drop_columns) & (set(options.date_columns) | set(options.ordinal_categories))
            or set(options.date_columns) & set(options.ordinal_categories)):
        raise EngineError("Preprocessing column roles must be disjoint.")
    generated = [f"{name}__{part}" for name in options.date_columns for part in DATE_PARTS]
    if set(generated).intersection(frame.columns) or any(
        not order or len(order) != len(set(order)) for order in options.ordinal_categories.values()
    ):
        raise EngineError("Date output names must be unused and ordinal orders must have unique values.")


def build_pipeline(frame, options, task, model, scaling):
    validate_columns(frame, options)
    scaler = scaling if options.scaling == "auto" else options.scaling
    number_steps = [("impute", SimpleImputer(strategy=options.numeric_imputation, fill_value=0))]
    if options.clip_outliers:
        number_steps.append(("clip", IQRClipper()))
    if scaler in SCALERS:
        number_steps.append(("scale", SCALERS[scaler]()))
    transformers = [("numeric", Pipeline(number_steps), numerical_columns)]
    for index, (column, order) in enumerate(options.ordinal_categories.items()):
        if column in numerical_columns(frame):
            raise EngineError("Convert explicitly ordinal values to categorical strings in the CSV.")
        ordinal = Pipeline([
            ("impute", SimpleImputer(strategy=options.categorical_imputation, fill_value="__missing__")),
            ("encode", OrdinalEncoder(categories=[order], handle_unknown="use_encoded_value", unknown_value=-1)),
        ])
        transformers.append((f"ordinal_{index}", ordinal, ColumnIfPresent(column)))
    unordered = Pipeline([
        ("impute", SimpleImputer(strategy=options.categorical_imputation, fill_value="__missing__")),
        ("encode", OneHotEncoder(handle_unknown="ignore", max_categories=32, sparse_output=False)),
    ])
    steps = [
        ("prepare", PrepareColumns(options)),
        ("transform", ColumnTransformer(transformers, remainder=unordered)),
        ("variance", VarianceThreshold(options.variance_threshold)),
    ]
    if options.select_k:
        if task not in CLASSIFICATION and task.value != "regression":
            raise EngineError("SelectKBest requires a supervised task.")
        steps.append(("select", BoundedSelectKBest(
            f_classif if task in CLASSIFICATION else f_regression, k=options.select_k
        )))
    return TrainingPipeline([*steps, ("model", model)])


class ColumnIfPresent:
    """Pick one explicitly ordered column if the fitted filter retained it."""

    def __init__(self, name):
        self.name = name

    def __call__(self, frame):
        return [self.name] if self.name in frame else []


def feature_report(pipeline, frame):
    prepare = pipeline.named_steps["prepare"]
    transform = pipeline.named_steps["transform"]
    names = []
    for name, estimator, columns in transform.transformers_:
        if not len(columns):
            continue
        if name == "remainder":
            names.extend(estimator.named_steps["encode"].get_feature_names_out([prepare.columns_[column] for column in columns]))
        else:
            names.extend(columns)
    support = pipeline.named_steps["variance"].get_support()
    selected = list(np.asarray(names)[support])
    dropped_variance = list(np.asarray(names)[~support])
    removed_selection = []
    if "select" in pipeline.named_steps:
        mask = pipeline.named_steps["select"].get_support()
        removed_selection = list(np.asarray(selected)[~mask])
        selected = list(np.asarray(selected)[mask])
    return {
        "original_feature_count": frame.shape[1], "final_feature_count": len(selected),
        "explicitly_removed": prepare.options.drop_columns,
        "constant_or_empty": prepare.removed_, "variance_removed": dropped_variance,
        "selection_removed": removed_selection, "retained_features": selected,
        "generated_features": [name for name in names if name not in frame.columns],
    }
