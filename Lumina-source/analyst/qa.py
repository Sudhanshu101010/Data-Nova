"""Question answering: the model plans, pandas computes, the model narrates.

Numbers always come from real aggregation, never from the language model, so
answers stay verifiable and can be defended in a room full of investors.
"""

from __future__ import annotations

import json
import re

import pandas as pd

from . import llm
from .loader import clean_text
from .profile import classify_columns, fmt, metric_format, pretty

AGG_WORDS = {
    "average": "mean", "avg": "mean", "mean": "mean", "typical": "mean", "per": "mean",
    "total": "sum", "sum": "sum", "overall": "sum", "how much": "sum",
    "how many": "count", "count": "count", "number of": "count", "volume": "count",
    "median": "median",
}
TIME_WORDS = ("over time", "trend", "month", "monthly", "quarter", "quarterly", "growth", "growth", "season")
SUMMARY_WORDS = ("summar", "overview", "tell me about", "what does this data", "key finding", "insight", "describe the data")
CORR_WORDS = ("correlat", "relationship", "related", "associated", "affect")
SYNONYMS = {
    "product": ("product", "item", "sku", "goods", "merchandise"),
    "category": ("category", "type", "line", "department"),
    "region": ("region", "area", "geography", "country", "market", "location", "state"),
    "segment": ("segment", "customer type", "tier", "customer"),
    "channel": ("channel", "source", "platform", "medium"),
}


# --------------------------------------------------------------------------- #
# Plan (what to compute) — either written by the local model or inferred
# --------------------------------------------------------------------------- #

def _value_exists(df: pd.DataFrame, column: str, op: str, value) -> bool:
    """Guard against filters the model invents: the value must really exist."""
    series = df[column]
    if pd.api.types.is_numeric_dtype(series):
        try:
            float(re.sub(r"[^0-9eE+\-.]", "", str(value)))
            return True
        except Exception:
            return False
    if pd.api.types.is_datetime64_any_dtype(series):
        return not pd.isna(pd.to_datetime(value, errors="coerce"))
    text = series.astype("string").dropna().str.lower()
    needle = str(value).strip().lower()
    if not needle:
        return False
    if op == "contains":
        return bool(text.str.contains(needle, regex=False, na=False).any())
    return bool((text == needle).any())


def _resolve(name: str | None, columns: list[str]) -> str | None:
    if not name:
        return None
    for column in columns:
        if column.lower() == str(name).strip().lower():
            return column
    for column in columns:
        if str(name).strip().lower() in column.lower():
            return column
    return None


def _mentions(text: str, column: str) -> bool:
    """True when the question names a column, allowing simple plurals."""
    name = column.lower()
    candidates = {name, name.replace("_", " "), pretty(column).lower()}
    for candidate in list(candidates):
        candidates.add(f"{candidate}s")
        if candidate.endswith("y"):
            candidates.add(f"{candidate[:-1]}ies")
    return any(candidate and candidate in text for candidate in candidates)


ASC_WORDS = ("lowest", "worst", "least", "fewest", "bottom", "weakest", "smallest", "cheapest")
TOTAL_WORDS = ("total", "overall", "altogether", "in total", "how much", "sum of", "grand total")


def heuristic_plan(df: pd.DataFrame, profile: dict, question: str) -> dict:
    kinds = classify_columns(df)
    lowered = question.lower()
    numbers = [c for c, k in kinds.items() if k == "number"]
    dims = [c for c, k in kinds.items() if k in ("category", "boolean")]
    # Wide text columns (product names, customers) are valid groupings too.
    dims += [c for c, k in kinds.items() if k == "text" and 2 <= int(df[c].nunique(dropna=True)) <= 500]
    time_col = profile.get("time_column")

    metric = profile.get("metric")

    # "most selling" style questions want a quantity measure when one exists
    if any(word in lowered for word in ("sell", "sold", "selling", "units", "quantity", "volume")):
        for candidate in numbers:
            if any(token in candidate.lower() for token in ("units", "quantity", "qty", "sold")):
                metric = candidate
                break

    for column in numbers:
        if _mentions(lowered, column):
            metric = column
            break

    group_by = None
    for column in dims:
        if _mentions(lowered, column):
            group_by = column
            break
    if group_by is None:
        for synonyms in SYNONYMS.values():
            if any(word in lowered for word in synonyms):
                group_by = next((c for c in dims if any(syn in c.lower() for syn in synonyms)), None)
                if group_by:
                    break

    is_summary = any(word in lowered for word in SUMMARY_WORDS)
    is_corr = any(word in lowered for word in CORR_WORDS) and len(numbers) >= 2
    is_time = bool(time_col) and any(word in lowered for word in TIME_WORDS)
    is_total = any(word in lowered for word in TOTAL_WORDS + ("how many", "number of", "count of"))

    shape = "scalar"
    if is_summary:
        shape = "summary"
    elif is_corr:
        shape = "correlation"
    elif is_time:
        shape = "time"
    elif group_by or (dims and not is_total):
        shape = "group"

    if shape == "group" and group_by is None:
        if dims:
            group_by = _resolve((profile.get("dimensions") or [None])[0], dims) or dims[0]

    agg = "sum" if (not metric or metric_format(metric) in ("currency", "number")) else "mean"
    for word, mapped in AGG_WORDS.items():
        if word in lowered:
            agg = mapped
            break
    if agg == "count":
        metric = None

    limit_match = re.search(r"top\s+(\d+)", lowered) or re.search(r"(\d+)\s+(?:best|top|biggest|worst|lowest|highest)", lowered)
    limit = int(limit_match.group(1)) if limit_match else (5 if shape in ("group", "time") else 10)
    limit = max(1, min(limit, 25))

    direction = "asc" if any(word in lowered for word in ASC_WORDS) else "desc"

    plan_extra: dict = {}
    if shape == "correlation":
        mentioned = [c for c in numbers if _mentions(lowered, c)]
        if len(mentioned) >= 2:
            plan_extra["x"], plan_extra["y"] = mentioned[0], mentioned[1]

    filters = []
    for column in dims:
        values = [clean_text(v) for v in df[column].astype("string").dropna().unique()]
        if len(values) > 40:
            continue
        for value in values:
            if len(value) >= 3 and value.lower() in lowered:
                filters.append({"column": column, "op": "==", "value": value})
                break

    # How much structure did the question itself give us? High confidence skips
    # the model planner entirely, which keeps answers fast and repeatable.
    confident = bool(is_summary or is_time or is_total or group_by)
    if metric and any(_mentions(lowered, c) for c in numbers):
        confident = True

    title = question.strip().rstrip("?")
    return {
        **plan_extra,
        "confidence": "high" if confident else "low",
        "shape": shape,
        "filters": filters[:2],
        "group_by": group_by,
        "time_grain": "month" if shape == "time" else None,
        "metric": metric,
        "agg": agg,
        "limit": limit,
        "sort": direction,
        "title": title[:80],
    }


def _plan_is_sane(df: pd.DataFrame, profile: dict, plan: dict, question: str) -> bool:
    """Local models propose odd plans. Keep only plans that match the question."""
    kinds = classify_columns(df)
    lowered = question.lower()
    numeric = [c for c, k in kinds.items() if k == "number"]
    dims = [c for c, k in kinds.items() if k in ("category", "boolean")]
    dims += [c for c, k in kinds.items() if k == "text" and 2 <= int(df[c].nunique(dropna=True)) <= 500]
    named_dims = [c for c in dims if _mentions(lowered, c)]

    if plan["shape"] == "group" and not plan.get("group_by"):
        return False
    if named_dims and plan["shape"] == "scalar":
        return False
    if any(word in lowered for word in SUMMARY_WORDS) and plan["shape"] != "summary":
        return False
    if plan["shape"] == "time" and not profile.get("time_column"):
        return False
    if plan["shape"] == "correlation" and len(numeric) < 2:
        return False
    if any(word in lowered for word in TOTAL_WORDS) and not named_dims and plan["shape"] != "scalar":
        return False

    named_metrics = [c for c in numeric if _mentions(lowered, c)]
    if named_metrics and plan.get("metric") and plan["metric"] not in named_metrics:
        return False
    asks_for_count = any(word in lowered for word in ("how many", "number of", "count of", "count the"))
    if named_metrics and not plan.get("metric") and not asks_for_count:
        return False
    return True


def _schema_for_prompt(df: pd.DataFrame, profile: dict) -> str:
    kinds = classify_columns(df)
    lines = []
    for column in df.columns:
        kind = kinds[column]
        extra = ""
        if kind == "number":
            series = df[column].astype("float64").dropna()
            if not series.empty:
                extra = f"min={series.min():.2f} max={series.max():.2f} mean={series.mean():.2f}"
        elif kind in ("category", "boolean"):
            values = [clean_text(v) for v in df[column].astype("string").dropna().unique()[:8]]
            extra = "values=" + ", ".join(values)
        elif kind == "date":
            dates = df[column].dropna()
            if not dates.empty:
                extra = f"{dates.min().date()} to {dates.max().date()}"
        lines.append(f"- {column} ({kind}) {extra}".strip())
    return "\n".join(lines)


def llm_plan(df: pd.DataFrame, profile: dict, question: str, model: str | None) -> dict | None:
    schema = _schema_for_prompt(df, profile)
    system = (
        "You convert a business question about a table into a JSON analysis plan. "
        "Reply with JSON only. Never explain. Use only column names from the schema.\n"
        "Plan keys:\n"
        '  "shape": "group" | "time" | "scalar" | "correlation" | "summary"\n'
        '  "filters": [{"column": "...", "op": "==" | "!=" | ">" | ">=" | "<" | "<=" | "contains", "value": "..."}]\n'
        '  "group_by": column name or null\n'
        '  "time_grain": "month" | "week" | "quarter" | null\n'
        '  "metric": numeric column or null (null means count rows)\n'
        '  "agg": "sum" | "mean" | "count" | "median" | "max" | "min"\n'
        '  "limit": integer 1-25\n'
        '  "sort": "desc" | "asc"\n'
        'Rules: "which/what <category> ..." -> shape group with that category in group_by. '
        '"total/overall" -> shape scalar. "over time/trend" -> shape time. '
        'Only add a filter when the question names a specific value.\n'
    )
    example = {
        "shape": "group", "filters": [], "group_by": profile.get("dimensions", [None])[0],
        "time_grain": None, "metric": profile.get("metric"), "agg": "sum", "limit": 5, "sort": "desc",
    }
    user = (
        f"TABLE SCHEMA\n{schema}\n\n"
        f"EXAMPLE PLAN\n{json.dumps(example)}\n\n"
        f"QUESTION\n{question}\n\n"
        "Return the JSON plan."
    )
    reply = llm.chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        model=model,
        json_mode=True,
        timeout=120,
        max_tokens=220,
    )
    plan = llm.extract_json(reply)
    if not plan:
        return None

    columns = list(df.columns)
    normalized = {
        "shape": plan.get("shape") if plan.get("shape") in ("group", "time", "scalar", "correlation", "summary") else "group",
        "filters": [],
        "group_by": _resolve(plan.get("group_by"), columns),
        "time_grain": plan.get("time_grain") if plan.get("time_grain") in ("month", "week", "quarter") else None,
        "metric": _resolve(plan.get("metric"), columns),
        "agg": plan.get("agg") if plan.get("agg") in ("sum", "mean", "count", "median", "max", "min") else "sum",
        "limit": int(plan.get("limit") or 5),
        "sort": "asc" if plan.get("sort") == "asc" else "desc",
        "title": question.strip().rstrip("?"),
        "planned_by": "model",
    }
    for item in plan.get("filters") or []:
        if not isinstance(item, dict):
            continue
        column = _resolve(item.get("column"), columns)
        op = item.get("op") or "=="
        value = item.get("value")
        if not column or value is None:
            continue
        # Only accept a filter the question actually asks for, and that exists.
        if str(value).strip().lower() not in question.lower():
            continue
        if not _value_exists(df, column, op, value):
            continue
        normalized["filters"].append({"column": column, "op": op, "value": value})
    if not _plan_is_sane(df, profile, normalized, question):
        return None
    return normalized


# --------------------------------------------------------------------------- #
# Execution
# --------------------------------------------------------------------------- #

def _coerce_value(series: pd.Series, value):
    if value is None:
        return None
    if pd.api.types.is_numeric_dtype(series):
        try:
            return float(re.sub(r"[^0-9eE+\-.]", "", str(value)))
        except Exception:
            return value
    if pd.api.types.is_datetime64_any_dtype(series):
        parsed = pd.to_datetime(value, errors="coerce")
        return None if pd.isna(parsed) else parsed
    return str(value)


def _apply_filters(df: pd.DataFrame, filters: list[dict]) -> pd.DataFrame:
    frame = df
    for item in filters:
        column = item.get("column")
        if column not in df.columns:
            continue
        series = frame[column]
        op = item.get("op") or "=="
        value = _coerce_value(series, item.get("value"))
        if value is None:
            continue
        try:
            if op == "==":
                if pd.api.types.is_numeric_dtype(series):
                    mask = (series.astype("float64") - float(value)).abs() < 1e-6
                elif pd.api.types.is_datetime64_any_dtype(series):
                    mask = series == value
                else:
                    mask = series.astype("string").str.lower() == str(value).lower()
            elif op in (">", ">=", "<", "<="):
                left = series.astype("float64") if pd.api.types.is_numeric_dtype(series) else series
                mask = {
                    ">": left > value, ">=": left >= value,
                    "<": left < value, "<=": left <= value,
                }[op]
            elif op == "!=":
                mask = series.astype("string").str.lower() != str(value).lower()
            elif op == "contains":
                mask = series.astype("string").str.lower().str.contains(str(value).lower(), na=False)
            else:
                continue
            frame = frame[mask.fillna(False)]
        except Exception:
            continue
    return frame


def _aggregate_series(series: pd.Series, how: str) -> float:
    series = series.dropna()
    if series.empty:
        return 0.0
    if how == "mean":
        return float(series.astype("float64").mean())
    if how == "median":
        return float(series.astype("float64").median())
    if how == "max":
        return float(series.astype("float64").max())
    if how == "min":
        return float(series.astype("float64").min())
    if how == "count":
        return float(series.count())
    return float(series.astype("float64").sum())


def execute(df: pd.DataFrame, plan: dict) -> dict:
    shape = plan.get("shape", "group")
    metric = plan.get("metric")
    agg = plan.get("agg", "sum")
    filters = plan.get("filters") or []
    subset = _apply_filters(df, filters)
    if subset.empty:
        return {
            "shape": "empty",
            "rows": [],
            "labels": [],
            "values": [],
            "total": 0.0,
            "n": 0,
            "filters": filters,
            "format": metric_format(metric) if metric else "number",
        }

    value_format = metric_format(metric) if metric else "number"
    result = {
        "shape": shape,
        "rows": [],
        "labels": [],
        "values": [],
        "total": None,
        "n": int(len(subset)),
        "filters": filters,
        "metric": metric,
        "agg": agg,
        "format": value_format,
    }

    if shape == "correlation":
        numeric = [c for c in subset.columns if pd.api.types.is_numeric_dtype(subset[c])]
        if len(numeric) < 2:
            return {**result, "shape": "empty"}
        frame = subset[numeric].astype("float64").dropna()
        corr = frame.corr()
        best = None
        wanted_x, wanted_y = plan.get("x"), plan.get("y")
        if wanted_x in numeric and wanted_y in numeric and wanted_x != wanted_y:
            value = corr.loc[wanted_x, wanted_y]
            if not pd.isna(value):
                best = (float(value), wanted_x, wanted_y)
        for i, a in enumerate(numeric):
            if best is not None:
                break
            for b in numeric[i + 1:]:
                value = corr.loc[a, b]
                if pd.isna(value):
                    continue
                if best is None or abs(float(value)) > abs(best[0]):
                    best = (float(value), a, b)
        if not best:
            return {**result, "shape": "empty"}
        value, a, b = best
        sample = frame[[a, b]].sample(min(350, len(frame)), random_state=1)
        result.update({
            "shape": "correlation",
            "labels": [],
            "values": [],
            "points": [{"x": round(float(x), 4), "y": round(float(y), 4)} for x, y in sample.itertuples(index=False)],
            "x_label": pretty(a),
            "y_label": pretty(b),
            "x_format": metric_format(a),
            "y_format": metric_format(b),
            "correlation": round(value, 3),
            "total": round(value, 3),
            "n": int(len(frame)),
        })
        return result

    if shape == "time" and plan.get("group_by") is None:
        time_cols = [c for c in subset.columns if pd.api.types.is_datetime64_any_dtype(subset[c])]
        if not time_cols:
            shape = "group"
        else:
            time_col = time_cols[0]
            grain = plan.get("time_grain") or "month"
            freq = {"month": "MS", "week": "W-MON", "quarter": "QS"}[grain]
            period = subset[time_col].dt.to_period({"month": "M", "week": "W", "quarter": "Q"}[grain]).dt.to_timestamp()
            if metric:
                grouped = subset.groupby(period)[metric].agg(
                    "mean" if agg == "mean" else ("sum" if agg in ("sum", "count") else agg)
                )
            else:
                grouped = subset.groupby(period).size()
            grouped = grouped.astype("float64").sort_index()
            if grain == "quarter":
                labels = [f"Q{stamp.quarter} {stamp.year}" for stamp in grouped.index]
            elif grain == "week":
                labels = [stamp.strftime("%d %b %Y") for stamp in grouped.index]
            else:
                labels = [stamp.strftime("%b %Y") for stamp in grouped.index]
            return {
                **result,
                "shape": "time",
                "grain": grain,
                "time_column": time_col,
                "labels": labels,
                "values": [round(float(v), 2) for v in grouped.values],
                "total": round(float(grouped.sum()), 2),
                "rows": [{"label": lab, "value": round(float(v), 2)} for lab, v in zip(labels, grouped.values)],
            }

    if shape in ("group", "time") and plan.get("group_by"):
        group_col = plan["group_by"]
        if group_col not in subset.columns:
            return {**result, "shape": "empty"}
        if metric:
            grouped = subset.groupby(group_col, dropna=True)[metric].agg(
                "mean" if agg == "mean" else ("sum" if agg in ("sum", "count") else agg)
            )
        else:
            grouped = subset.groupby(group_col, dropna=True).size()
        grouped = grouped.astype("float64")
        ascending = plan.get("sort") == "asc"
        grouped = grouped.sort_values(ascending=ascending)
        limit = max(1, min(int(plan.get("limit") or 10), 25))
        head = grouped.head(limit)
        labels = [clean_text(i) for i in head.index]
        values = [round(float(v), 2) for v in head.values]
        return {
            **result,
            "shape": "group",
            "group_by": group_col,
            "labels": labels,
            "values": values,
            "rows": [{"label": lab, "value": val} for lab, val in zip(labels, values)],
            "total": round(float(grouped.sum()), 2),
            "group_count": int(len(grouped)),
            "n": int(len(subset)),
        }

    # scalar
    if metric:
        value = _aggregate_series(subset[metric], agg if agg != "count" else "count")
    else:
        value = float(len(subset))
    overall = _aggregate_series(df[metric], agg) if (metric and agg not in ("count",)) else float(len(df))
    return {
        **result,
        "shape": "scalar",
        "value": round(float(value), 2),
        "overall": round(float(overall), 2),
        "total": round(float(value), 2),
        "agg_label": {"sum": "Total", "mean": "Average", "median": "Median", "max": "Maximum",
                      "min": "Minimum", "count": "Count"}.get(agg, "Total"),
    }


# --------------------------------------------------------------------------- #
# Narration — facts are computed, never invented
# --------------------------------------------------------------------------- #

def _facts_for(result: dict, plan: dict) -> list[str]:
    shape = result.get("shape")
    kind = result.get("format", "number")
    metric_label = pretty(result.get("metric")) if result.get("metric") else "records"
    agg = plan.get("agg", "sum")
    agg_word = {"sum": "total", "mean": "average", "median": "median", "max": "highest",
                "min": "lowest", "count": "count"}.get(agg, "total")
    facts: list[str] = []

    if shape == "group":
        rows = result["rows"]
        if not rows:
            return ["No rows matched the filter."]
        total = result.get("total") or 0
        leader = rows[0]
        ascending = plan.get("sort") == "asc"
        facts.append(
            f"{leader['label']} has the {'lowest' if ascending else 'highest'} "
            f"{agg_word} {metric_label} at {fmt(leader['value'], kind)}."
        )
        if len(rows) > 1:
            runner = rows[1]
            if runner["value"] and not ascending:
                facts.append(
                    f"It is {leader['value'] / runner['value']:.2f}x the second place ({runner['label']}, "
                    f"{fmt(runner['value'], kind)})."
                )
            if total and agg == "sum" and not ascending:
                facts.append(f"That is {leader['value'] / total * 100:.1f}% of the {fmt(total, kind)} across all groups.")
        if len(rows) > 2:
            last = rows[-1]
            facts.append(f"The {'highest' if ascending else 'lowest'} shown is {last['label']} at {fmt(last['value'], kind)}.")
        facts.append(f"Based on {result.get('n', 0):,} records across {result.get('group_count', len(rows))} {pretty(plan.get('group_by') or 'groups').lower()} groups.")

    elif shape == "time":
        values = result["values"]
        labels = result["labels"]
        if len(values) >= 2:
            first, last = values[0], values[-1]
            change = ((last - first) / abs(first) * 100) if abs(first) > 1e-9 else 0.0
            facts.append(f"{metric_label} moved from {fmt(first, kind)} in {labels[0]} to {fmt(last, kind)} in {labels[-1]} ({change:+.1f}%).")
            peak = max(range(len(values)), key=lambda i: values[i])
            low = min(range(len(values)), key=lambda i: values[i])
            facts.append(f"The strongest period was {labels[peak]} at {fmt(values[peak], kind)}; the weakest was {labels[low]} at {fmt(values[low], kind)}.")
            facts.append(f"Average per {result.get('grain', 'month')} is {fmt(sum(values) / len(values), kind)} over {len(values)} periods.")

    elif shape == "scalar":
        if agg == "count" and not result.get("metric"):
            facts.append(f"The filtered selection contains {fmt(result.get('value'), 'number')} records.")
        else:
            facts.append(
                f"{result.get('agg_label', 'Total')} {metric_label} is {fmt(result.get('value'), kind)} "
                f"across {result.get('n', 0):,} records."
            )
        if result.get("overall") and abs(result["overall"]) > 1e-9 and result.get("value") is not None:
            diff = result["value"] - result["overall"]
            if abs(diff) > 1e-9:
                facts.append(f"The whole dataset figure is {fmt(result['overall'], kind)}, a difference of {fmt(diff, kind)}.")

    elif shape == "correlation":
        r = result.get("correlation", 0)
        facts.append(f"Pearson correlation between {result.get('x_label')} and {result.get('y_label')} is {r:.3f} across {result.get('n', 0):,} records.")
        trend = "positive" if r > 0 else "negative"
        facts.append(f"This is a {abs(r) * 100:.0f}% {trend} linear relationship after dropping missing values.")

    if plan.get("filters"):
        described = ", ".join(f"{pretty(f['column'])} {f.get('op', '==')} {f.get('value')}" for f in plan["filters"])
        facts.append(f"Filters applied: {described}.")

    return facts


def _chart_for(result: dict, plan: dict) -> dict | None:
    shape = result.get("shape")
    kind = result.get("format", "number")
    if shape == "group" and result.get("labels"):
        return {
            "type": "bar",
            "title": f"{pretty(result.get('metric') or 'Records')} by {pretty(result.get('group_by') or '')}",
            "labels": result["labels"],
            "series": [{"name": pretty(result.get("metric") or "Records"), "data": result["values"]}],
            "format": kind,
            "horizontal": len(result["labels"]) > 6,
        }
    if shape == "time" and result.get("labels"):
        return {
            "type": "line",
            "title": f"{pretty(result.get('metric') or 'Records')} by {result.get('grain', 'month')}",
            "labels": result["labels"],
            "series": [{"name": pretty(result.get("metric") or "Records"), "data": result["values"]}],
            "format": kind,
        }
    if shape == "correlation" and result.get("points"):
        return {
            "type": "scatter",
            "title": f"{result['x_label']} vs {result['y_label']}",
            "labels": [],
            "series": [{"name": "Records", "data": result["points"]}],
            "format": "number",
            "x_label": result["x_label"],
            "y_label": result["y_label"],
            "x_format": result.get("x_format", "number"),
            "y_format": result.get("y_format", "number"),
        }
    return None


NUMBER_RE = re.compile(r"(-?\d[\d,]*(?:\.\d+)?)\s*([kmb])?", re.IGNORECASE)


def _number_set(text: str) -> set[float]:
    found: set[float] = set()
    for match in NUMBER_RE.finditer(text or ""):
        try:
            value = float(match.group(1).replace(",", ""))
        except ValueError:
            continue
        multiplier = {"k": 1e3, "m": 1e6, "b": 1e9}.get((match.group(2) or "").lower(), 1)
        found.add(round(value * multiplier, 4))
    return found


def _verified_narrative(narrative: str | None, facts: list[str]) -> str | None:
    """Reject prose that introduces a number we did not compute ourselves."""
    if not narrative:
        return None
    known = _number_set(" ".join(facts))
    for value in _number_set(narrative):
        if value == 0:
            continue
        if any(abs(value - candidate) <= max(abs(candidate) * 0.02, 0.51) for candidate in known):
            continue
        return None
    return narrative


def _rule_based_answer(result: dict, plan: dict) -> str:
    shape = result.get("shape")
    kind = result.get("format", "number")
    metric_label = pretty(result.get("metric")) if result.get("metric") else "records"
    if shape == "empty":
        return "No records matched that question — try removing a filter or naming a different column."
    if shape == "group" and result.get("rows"):
        rows = result["rows"]
        total = result.get("total") or 0
        ascending = plan.get("sort") == "asc"
        leader = rows[0]
        if ascending:
            highest = max(row["value"] for row in rows)
            return (
                f"**{leader['label']}** has the lowest {metric_label.lower()} at **{fmt(leader['value'], kind)}**, "
                f"against a high of {fmt(highest, kind)} across the {len(rows)} groups shown."
            )
        text = f"**{leader['label']}** leads with **{fmt(leader['value'], kind)}** in {metric_label.lower()}"
        if total and plan.get("agg", "sum") == "sum":
            text += f", which is {leader['value'] / total * 100:.1f}% of the {fmt(total, kind)} total"
        if len(rows) > 1:
            runner = rows[1]
            if runner["value"] and leader["value"] / runner["value"] >= 1.15:
                text += f" — {leader['value'] / runner['value']:.1f}× the next best ({runner['label']}, {fmt(runner['value'], kind)})"
            elif runner["value"]:
                text += f", just ahead of {runner['label']} ({fmt(runner['value'], kind)})"
        return text + "."
    if shape == "time" and len(result.get("values", [])) >= 2:
        values, labels = result["values"], result["labels"]
        change = (values[-1] - values[0]) / abs(values[0]) * 100 if abs(values[0]) > 1e-9 else 0
        return (
            f"{metric_label} went from **{fmt(values[0], kind)}** in {labels[0]} to **{fmt(values[-1], kind)}** "
            f"in {labels[-1]} ({change:+.1f}%). The peak was **{labels[values.index(max(values))]}** at "
            f"{fmt(max(values), kind)}."
        )
    if shape == "scalar":
        if agg == "count" and not result.get("metric"):
            return f"This dataset has **{int(result.get('value') or 0):,} records** matching the question."
        return f"**{result.get('agg_label', 'Total')} {metric_label.lower()}** is **{fmt(result.get('value'), kind)}** across {result.get('n', 0):,} records."
    if shape == "correlation":
        r = result.get("correlation", 0)
        strength = "strong" if abs(r) >= 0.7 else "moderate" if abs(r) >= 0.45 else "weak"
        return (
            f"There is a **{strength} {'positive' if r > 0 else 'negative'} relationship** (r = {r:.2f}) between "
            f"{result.get('x_label')} and {result.get('y_label')}."
        )
    return "I could not compute that from this dataset."


def answer_question(df: pd.DataFrame, profile: dict, question: str, model: str | None = None) -> dict:
    plan = None
    baseline = heuristic_plan(df, profile, question)
    if model and baseline.get("confidence") != "high":
        plan = llm_plan(df, profile, question, model)
    if plan:
        plan["planned_by"] = "model"
    else:
        plan = baseline
        plan["planned_by"] = "rules"

    if plan.get("shape") == "summary":
        # A summary is pure restatement, so it is composed from the verified
        # insights instead of being rewritten by the model.
        highlights = profile.get("insights", [])[:4]
        facts = [f"{item['title']}: {item['body']}" for item in highlights]
        return {
            "answer": " ".join(item["body"] for item in highlights) or insights_body(profile)[0],
            "facts": facts,
            "chart": None,
            "table": [],
            "plan": plan,
            "engine": "rules",
            "model": None,
        }

    result = execute(df, plan)

    if result.get("shape") == "empty":
        return {
            "answer": _rule_based_answer(result, plan),
            "facts": [],
            "chart": None,
            "table": [],
            "plan": plan,
            "engine": "rules",
            "model": None,
        }

    facts = _facts_for(result, plan)
    narrative = None
    if model and facts and plan.get("sort") != "asc":
        narrative = _verified_narrative(llm.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "You are a data analyst presenting to executives. Using ONLY the computed facts, "
                        "answer the question in at most 3 sentences. Lead with the number that matters. "
                        "Quote numbers exactly as written, never convert units and never do new arithmetic. "
                        "No markdown headings, no bullet list."
                    ),
                },
                {"role": "user", "content": "Computed facts:\n- " + "\n- ".join(facts) + f"\n\nQuestion: {question}"},
            ],
            model=model,
            temperature=0.2,
            timeout=180,
        ), facts)

    table = []
    if result.get("shape") in ("group", "time"):
        total = result.get("total") or 0
        for row in result.get("rows", [])[:12]:
            share = (row["value"] / total * 100) if total else None
            table.append({
                "label": row["label"],
                "value": row["value"],
                "display": fmt(row["value"], result.get("format", "number")),
                "share": None if share is None else round(share, 1),
            })

    return {
        "answer": narrative or _rule_based_answer(result, plan),
        "facts": facts,
        "chart": _chart_for(result, plan),
        "table": table,
        "plan": plan,
        "engine": "llm" if narrative else "rules",
        "model": model if narrative else None,
        "result": {k: v for k, v in result.items() if k not in ("rows", "values")},
    }


def insights_body(profile: dict) -> list[str]:
    return [f"{item['title']} — {item['body']}" for item in profile.get("insights", [])[:4]]
