"""Automatic profiling: schema, KPIs, insights and chart specifications."""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

from .loader import clean_text

RATE_HINTS = (
    "rate", "pct", "percent", "margin", "ratio", "score", "nps", "satisfaction",
    "index", "avg", "average", "discount", "price", "age", "rating",
)
DIM_HINTS = (
    "region", "category", "product", "segment", "channel", "country", "state",
    "city", "department", "plan", "type", "status", "brand", "team", "source",
    "campaign", "tier", "group", "industry", "gender", "payment", "store",
)
# Business-priority of a grouping column when choosing the headline chart.
DIM_BONUS = {
    "product": 14, "item": 12, "sku": 10, "plan": 12, "category": 10,
    "segment": 5, "region": 6, "country": 6, "channel": 3, "city": 4,
    "campaign": 6, "department": 6, "brand": 8, "store": 8,
}
METRIC_HINTS = (
    "revenue", "sales", "amount", "total", "gmv", "profit", "income", "mrr", "arr",
    "units", "quantity", "qty", "spend", "cost", "price", "count", "value",
)
AUTO_DROP = ("id", "index", "unnamed", "row", "serial", "uuid", "key", "code")
DATE_FMT = "%b %Y"


ACRONYMS = {"mrr", "arr", "nps", "gmv", "roi", "ctr", "aov", "cogs", "cac", "ltv", "arpu", "sku", "kpi"}


def pretty(name: str) -> str:
    text = re.sub(r"[_\-]+", " ", str(name)).strip()
    text = re.sub(r"\s+", " ", text)
    if text.isupper() and len(text) <= 5:
        return text
    words = [word.upper() if word.lower() in ACRONYMS else word for word in text.split(" ")]
    text = " ".join(words)
    return text[:1].upper() + text[1:]


def metric_format(name: str) -> str:
    lowered = name.lower()
    if any(token in lowered for token in ("pct", "percent", "rate", "margin", "discount", "share", "ratio")):
        return "percent"
    if any(token in lowered for token in ("revenue", "sales", "amount", "price", "cost", "profit", "spend",
                                          "income", "gmv", "mrr", "arr", "salary", "budget", "fee")):
        return "currency"
    return "number"


def fmt(value: float | None, kind: str = "number") -> str:
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return "—"
    number = float(value)
    magnitude = abs(number)
    if kind == "percent":
        return f"{number:,.1f}%"
    prefix = "$" if kind == "currency" else ""
    sign = "-" if number < 0 else ""
    magnitude = abs(number)
    if magnitude >= 1_000_000_000:
        return f"{sign}{prefix}{magnitude / 1_000_000_000:.2f}B"
    if magnitude >= 1_000_000:
        return f"{sign}{prefix}{magnitude / 1_000_000:.2f}M"
    if magnitude >= 10_000:
        return f"{sign}{prefix}{magnitude / 1000:,.0f}K"
    if magnitude >= 1_000:
        return f"{sign}{prefix}{magnitude / 1000:,.1f}K"
    if magnitude >= 100:
        return f"{sign}{prefix}{magnitude:,.0f}"
    if magnitude >= 10:
        return f"{sign}{prefix}{magnitude:,.1f}"
    if magnitude > 0:
        return f"{sign}{prefix}{magnitude:,.2f}".rstrip("0").rstrip(".")
    return f"{prefix}0"


def pct(value: float, digits: int = 1) -> str:
    return f"{value:,.{digits}f}%"


# --------------------------------------------------------------------------- #
# Column classification
# --------------------------------------------------------------------------- #

def classify_columns(df: pd.DataFrame) -> dict[str, str]:
    kinds: dict[str, str] = {}
    rows = max(1, len(df))
    for column in df.columns:
        series = df[column]
        if pd.api.types.is_bool_dtype(series):
            kinds[column] = "boolean"
            continue
        if pd.api.types.is_datetime64_any_dtype(series):
            kinds[column] = "date"
            continue
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            unique = int(series.nunique(dropna=True))
            kinds[column] = "category" if unique <= 2 else "number"
            continue
        unique = int(series.nunique(dropna=True))
        if unique <= 60 and unique / rows <= 0.5:
            kinds[column] = "category"
        elif unique <= 12:
            kinds[column] = "category"
        else:
            kinds[column] = "text"
    return kinds


def _is_auxiliary(name: str, rows: int, unique: int) -> bool:
    lowered = name.lower()
    if unique >= rows * 0.9 and any(token in lowered for token in AUTO_DROP):
        return True
    if lowered in ("id", "index"):
        return True
    return False


def pick_metric(df: pd.DataFrame, kinds: dict[str, str]) -> str | None:
    numbers = [c for c, k in kinds.items() if k == "number"]
    numbers = [c for c in numbers if not _is_auxiliary(c, len(df), int(df[c].nunique(dropna=True)))]
    if not numbers:
        return None
    scored: list[tuple[float, str]] = []
    for column in numbers:
        lowered = column.lower()
        score = 0.0
        for rank, hint in enumerate(METRIC_HINTS):
            if hint in lowered:
                score += 100 - rank * 4
                break
        if any(token in lowered for token in ("id", "year", "zip", "code")):
            score -= 80
        coverage = float(df[column].notna().mean())
        score += coverage * 10
        scored.append((score, column))
    scored.sort(reverse=True)
    return scored[0][1]


def pick_time(df: pd.DataFrame, kinds: dict[str, str]) -> str | None:
    scored: list[tuple[float, str]] = []
    for column, kind in kinds.items():
        if kind != "date":
            continue
        lowered = column.lower()
        score = float(df[column].notna().mean()) * 10
        if any(token in lowered for token in ("order", "created", "invoice", "signup", "transact", "purchase", "book")):
            score += 8
        if any(token in lowered for token in ("ship", "deliver", "end", "due", "close")):
            score -= 5
        scored.append((score, column))
    if not scored:
        return None
    scored.sort(reverse=True)
    return scored[0][1]


def dimension_candidates(df: pd.DataFrame, kinds: dict[str, str], exclude: set[str]) -> list[str]:
    rows = max(1, len(df))
    candidates: list[tuple[float, str]] = []
    for column, kind in kinds.items():
        if column in exclude or kind not in ("category", "boolean", "text"):
            continue
        unique = int(df[column].nunique(dropna=True))
        if kind == "text":
            # Name-like free text (product names, customers) is usable for top-N,
            # but must never outrank a clean low-cardinality dimension.
            if unique < 2 or unique > 500 or unique > rows * 0.5:
                continue
            if not any(hint in column.lower() for hint in DIM_HINTS + ("name", "customer", "supplier", "vendor")):
                continue
        elif unique < 2 or unique > 30:
            continue
        if unique >= rows * 0.9:
            continue
        lowered = column.lower()
        score = 0.0
        if any(hint in lowered for hint in DIM_HINTS):
            score += 60
        for hint, bonus in DIM_BONUS.items():
            if hint in lowered:
                score += bonus
                break
        score += 20 - min(abs(unique - 9) * 1.1, 46)
        score += float(df[column].notna().mean()) * 8
        candidates.append((score, column))
    candidates.sort(reverse=True)
    return [column for _, column in candidates]


# --------------------------------------------------------------------------- #
# Aggregation helpers
# --------------------------------------------------------------------------- #

def agg_for_metric(name: str) -> str:
    return "mean" if any(token in name.lower() for token in RATE_HINTS) else "sum"


def _aggregate(series: pd.Series, how: str) -> float:
    series = series.dropna()
    if series.empty:
        return float("nan")
    if how == "mean":
        return float(series.mean())
    if how == "median":
        return float(series.median())
    if how == "max":
        return float(series.max())
    if how == "min":
        return float(series.min())
    if how == "count":
        return float(series.count())
    return float(series.sum())


def _monthly(df: pd.DataFrame, time_col: str, metric: str | None, how: str) -> pd.Series:
    frame = df[[time_col] + ([metric] if metric else [])].dropna(subset=[time_col])
    if frame.empty:
        return pd.Series(dtype="float64")
    periods = frame[time_col].dt.to_period("M").dt.to_timestamp()
    if metric:
        grouped = frame.groupby(periods)[metric]
        values = grouped.agg("mean" if how == "mean" else ("sum" if how == "sum" else how))
    else:
        values = frame.groupby(periods).size().astype("float64")
    values = values.astype("float64")
    if not values.empty and how == "sum":
        full_index = pd.date_range(values.index.min(), values.index.max(), freq="MS")
        values = values.reindex(full_index, fill_value=0.0)
    # A partially covered final month distorts comparisons, so drop it.
    if len(values) > 1:
        last_start = values.index[-1]
        latest = frame[time_col].max()
        covered = (latest.normalize() - last_start).days + 1
        if covered < last_start.days_in_month * 0.6:
            values = values.iloc[:-1]
    return values


def _month_label(stamp: pd.Timestamp) -> str:
    return stamp.strftime(DATE_FMT)


# --------------------------------------------------------------------------- #
# Profiling entry point
# --------------------------------------------------------------------------- #

def build_profile(df: pd.DataFrame, dataset_id: str, name: str, notes: list[str]) -> dict:
    rows, columns = len(df), len(df.columns)
    kinds = classify_columns(df)
    metric = pick_metric(df, kinds)
    time_col = pick_time(df, kinds)
    how = agg_for_metric(metric) if metric else "count"
    metric_kind = metric_format(metric) if metric else "number"
    dims = dimension_candidates(df, kinds, exclude={metric} if metric else set())
    primary_dim = dims[0] if dims else None
    secondary_dim = dims[1] if len(dims) > 1 else None

    numeric_cols = [c for c, k in kinds.items() if k == "number"]
    charts: list[dict] = []
    insights: list[dict] = []

    # ---- time series -------------------------------------------------------- #
    monthly = _monthly(df, time_col, metric, how) if (time_col and metric) else pd.Series(dtype="float64")
    growth = _growth(monthly)
    if not monthly.empty and len(monthly) >= 3 and metric:
        tail = monthly.tail(24)
        charts.append({
            "id": "trend",
            "type": "line",
            "title": f"{pretty(metric)} over time",
            "subtitle": "Monthly " + ("average" if how == "mean" else "total"),
            "labels": [_month_label(i) for i in tail.index],
            "series": [{"name": pretty(metric), "data": [round(float(v), 2) for v in tail.values]}],
            "format": metric_kind,
            "icon": "trend",
        })

    # ---- top dimension ------------------------------------------------------ #
    top_table: pd.DataFrame | None = None
    if primary_dim and metric:
        grouped = df.groupby(primary_dim, dropna=True)[metric]
        values = grouped.agg("mean" if how == "mean" else "sum").astype("float64")
        values = values.sort_values(ascending=False)
        top_table = values
        head = values.head(9)
        charts.append({
            "id": "top_dim",
            "type": "bar",
            "title": f"{pretty(metric)} by {pretty(primary_dim)}",
            "subtitle": ("Average per record" if how == "mean" else "Total") + ", highest first",
            "labels": [clean_text(i) for i in head.index],
            "series": [{"name": pretty(metric), "data": [round(float(v), 2) for v in head.values]}],
            "format": metric_kind,
            "horizontal": len(head) > 5,
            "icon": "bar",
        })

    # ---- second dimension (mix) --------------------------------------------- #
    if secondary_dim and metric and len(dims) > 1:
        grouped = df.groupby(secondary_dim, dropna=True)[metric]
        values = grouped.agg("mean" if how == "mean" else "sum").astype("float64")
        values = values.sort_values(ascending=False)
        if len(values) > 6:
            head = values.head(6).copy()
            rest = float(values.iloc[6:].sum())
            head.loc["Other"] = rest
            values = head
        charts.append({
            "id": "mix",
            "type": "doughnut",
            "title": f"Mix by {pretty(secondary_dim)}",
            "subtitle": f"Share of {pretty(metric).lower()}",
            "labels": [clean_text(i) for i in values.index],
            "series": [{"name": pretty(metric), "data": [round(float(v), 2) for v in values.values]}],
            "format": metric_kind,
        })

    # ---- distribution ------------------------------------------------------- #
    if metric:
        sample = df[metric].dropna().astype("float64")
        if len(sample) >= 20 and sample.nunique() > 5:
            counts, edges = np.histogram(sample, bins=12)
            labels = [f"{fmt(edges[i], metric_kind)}–{fmt(edges[i + 1], metric_kind)}" for i in range(len(edges) - 1)]
            charts.append({
                "id": "spread",
                "type": "bar",
                "title": f"Distribution of {pretty(metric)}",
                "subtitle": "How records spread across the range",
                "labels": labels,
                "series": [{"name": "Records", "data": [int(c) for c in counts]}],
                "format": "number",
                "compact": True,
            })

    # ---- correlation scatter ------------------------------------------------ #
    scatter = _best_scatter(df, numeric_cols, kinds)
    if scatter:
        charts.append(scatter)

    # ---- average comparison (best performing by average) -------------------- #
    if primary_dim and metric and how == "sum":
        grouped = df.groupby(primary_dim, dropna=True)[metric].mean().astype("float64").sort_values(ascending=False)
        if len(grouped) >= 2:
            head = grouped.head(8)
            charts.append({
                "id": "averages",
                "type": "bar",
                "title": f"Average {pretty(metric).lower()} by {pretty(primary_dim)}",
                "subtitle": "Where each unit of value is largest",
                "labels": [clean_text(i) for i in head.index],
                "series": [{"name": f"Avg {pretty(metric).lower()}", "data": [round(float(v), 2) for v in head.values]}],
                "format": metric_kind,
                "horizontal": len(head) > 5,
            })

    # ---- insights ----------------------------------------------------------- #
    insights = _build_insights(
        df=df,
        metric=metric,
        metric_kind=metric_kind,
        how=how,
        primary_dim=primary_dim,
        secondary_dim=secondary_dim,
        top_table=top_table,
        monthly=monthly,
        growth=growth,
        kinds=kinds,
        numeric_cols=numeric_cols,
        scatter=scatter,
    )

    kpis = _build_kpis(df, metric, metric_kind, how, monthly, growth, dims, top_table, time_col, notes)
    columns_info = _column_info(df, kinds)

    return {
        "id": dataset_id,
        "name": name,
        "shape": {"rows": rows, "columns": columns},
        "metric": metric,
        "metric_label": pretty(metric) if metric else None,
        "metric_format": metric_kind,
        "time_column": time_col,
        "dimensions": [pretty(d) for d in dims[:4]],
        "columns": columns_info,
        "kpis": kpis,
        "charts": charts,
        "insights": insights,
        "notes": notes,
        "preset_questions": _preset_questions(metric, metric_kind, primary_dim, secondary_dim, time_col, numeric_cols),
        "date_range": _date_range(df, time_col),
    }


def _date_range(df: pd.DataFrame, time_col: str | None) -> dict | None:
    if not time_col:
        return None
    series = df[time_col].dropna()
    if series.empty:
        return None
    return {"start": series.min().strftime("%d %b %Y"), "end": series.max().strftime("%d %b %Y")}


def _growth(monthly: pd.Series) -> float | None:
    if len(monthly) < 6:
        return None
    recent = float(monthly.tail(3).sum())
    previous = float(monthly.iloc[-6:-3].sum())
    if abs(previous) < 1e-9:
        return None
    return (recent - previous) / abs(previous) * 100


def _best_scatter(df: pd.DataFrame, numeric_cols: list[str], kinds: dict[str, str]) -> dict | None:
    usable = [c for c in numeric_cols if df[c].notna().sum() >= 30]
    if len(usable) < 2:
        return None
    frame = df[usable].astype("float64").dropna()
    if len(frame) < 30:
        return None
    corr = frame.corr()
    best: tuple[float, str, str] | None = None
    for i, a in enumerate(usable):
        for b in usable[i + 1:]:
            value = corr.loc[a, b]
            if pd.isna(value):
                continue
            if abs(float(value)) < 0.35:
                continue
            if best is None or abs(float(value)) > abs(best[0]):
                best = (float(value), a, b)
    if not best:
        return None
    strength, a, b = best
    sample = frame[[a, b]].sample(min(350, len(frame)), random_state=3)
    points = [{"x": round(float(x), 4), "y": round(float(y), 4)} for x, y in sample.itertuples(index=False)]
    return {
        "id": "scatter",
        "type": "scatter",
        "title": f"{pretty(a)} vs {pretty(b)}",
        "subtitle": f"Relationship strength r = {strength:.2f}",
        "labels": [],
        "series": [{"name": "Records", "data": points}],
        "format": "number",
        "x_label": pretty(a),
        "y_label": pretty(b),
        "x_format": metric_format(a),
        "y_format": metric_format(b),
        "correlation": round(strength, 3),
    }


def _top_share(top_table: pd.DataFrame | None) -> tuple[str, float, float, int] | None:
    if top_table is None or top_table.empty:
        return None
    total = float(top_table.sum())
    if abs(total) < 1e-9:
        return None
    leader = clean_text(top_table.index[0])
    share = float(top_table.iloc[0]) / total * 100
    top3 = float(top_table.head(3).sum()) / total * 100
    return leader, share, top3, len(top_table)


def _build_insights(**ctx) -> list[dict]:
    df: pd.DataFrame = ctx["df"]
    metric = ctx["metric"]
    metric_kind = ctx["metric_kind"]
    how = ctx["how"]
    primary_dim = ctx["primary_dim"]
    top_table = ctx["top_table"]
    monthly: pd.Series = ctx["monthly"]
    growth = ctx["growth"]
    kinds = ctx["kinds"]
    numeric_cols = ctx["numeric_cols"]
    scatter = ctx["scatter"]
    insights: list[dict] = []
    metric_name = pretty(metric).lower() if metric else "records"

    if metric and top_table is not None and len(top_table) > 1:
        share = _top_share(top_table)
        if share:
            leader, leader_share, top3_share, count = share
            second = clean_text(top_table.index[1])
            second_value = float(top_table.iloc[1])
            multiple = float(top_table.iloc[0]) / second_value if abs(second_value) > 1e-9 else None
            body = (
                f"{leader} leads {metric_name} with {fmt(float(top_table.iloc[0]), metric_kind)} — "
                f"{pct(leader_share)} of the total"
            )
            if multiple and multiple > 1.02:
                body += f" and {multiple:.1f}× the next best ({second})"
            body += f". The top three {pretty(primary_dim).lower()} values account for {pct(top3_share)}."
            insights.append({
                "id": "leader",
                "tag": "Concentration",
                "title": f"{pretty(primary_dim)}: {leader} is #1",
                "body": body,
                "chart": "top_dim",
                "weight": 110,
            })

    if growth is not None and metric and len(monthly) >= 6:
        direction = "up" if growth >= 0 else "down"
        recent = float(monthly.tail(3).sum())
        previous = float(monthly.iloc[-6:-3].sum())
        insights.append({
            "id": "growth",
            "tag": "Momentum",
            "title": f"{pretty(metric)} {direction} {abs(growth):.1f}% in the last quarter",
            "body": (
                f"The last three months produced {fmt(recent, metric_kind)} versus "
                f"{fmt(previous, metric_kind)} in the three months before that — "
                f"a {abs(growth):.1f}% {'gain' if growth >= 0 else 'decline'}."
            ),
            "chart": "trend",
            "weight": 60 + abs(growth),
        })

    if metric and monthly is not None and not monthly.empty and len(monthly) >= 3:
        peak_month = monthly.idxmax()
        insights.append({
            "id": "peak",
            "tag": "Timing",
            "title": f"Peak month: {peak_month.strftime('%B %Y')}",
            "body": (
                f"{peak_month.strftime('%b %Y')} delivered {fmt(float(monthly.max()), metric_kind)} — "
                f"{float(monthly.max()) / float(monthly.mean()):.1f}× the monthly average of "
                f"{fmt(float(monthly.mean()), metric_kind)}."
            ),
            "chart": "trend",
            "weight": 40,
        })

    # profit / margin style insight
    revenue_col = next((c for c in numeric_cols if "revenue" in c.lower() or "sales" in c.lower()), None)
    profit_col = next((c for c in numeric_cols if "profit" in c.lower() or "margin" in c.lower()), None)
    if revenue_col and profit_col and primary_dim:
        frame = df[[primary_dim, revenue_col, profit_col]].dropna()
        if len(frame) > 10:
            total_rev = float(frame[revenue_col].sum())
            total_profit = float(frame[profit_col].sum())
            if abs(total_rev) > 1e-9:
                margin = total_profit / total_rev * 100
                by_dim = frame.groupby(primary_dim)[[revenue_col, profit_col]].sum()
                by_dim = by_dim[by_dim[revenue_col].abs() > 1e-9]
                margins = (by_dim[profit_col] / by_dim[revenue_col] * 100).sort_values(ascending=False)
                best_dim = clean_text(margins.index[0]) if not margins.empty else None
                body = f"Overall {pretty(profit_col).lower()} margin is {pct(margin)}."
                if best_dim:
                    body += (
                        f" {best_dim} is the most efficient {pretty(primary_dim).lower()} at "
                        f"{pct(float(margins.iloc[0]))}."
                    )
                insights.append({
                    "id": "margin",
                    "tag": "Unit economics",
                    "title": f"Margin sits at {pct(margin)}",
                    "body": body,
                    "chart": "top_dim",
                    "weight": 50 + abs(margin),
                })

    if scatter:
        r = scatter["correlation"]
        strength = "strong" if abs(r) >= 0.7 else "moderate" if abs(r) >= 0.45 else "weak"
        insights.append({
            "id": "correlation",
            "tag": "Relationship",
            "title": f"{scatter['x_label']} and {scatter['y_label']} move together",
            "body": (
                f"A {strength} {'positive' if r > 0 else 'negative'} correlation (r = {r:.2f}) explains part of "
                f"the variance between {scatter['x_label'].lower()} and {scatter['y_label'].lower()}."
            ),
            "chart": "scatter",
            "weight": abs(r) * 45,
        })

    if metric:
        sample = df[metric].dropna().astype("float64")
        if len(sample) > 20:
            q1, q3 = float(sample.quantile(0.25)), float(sample.quantile(0.75))
            spread = q3 - q1
            if spread > 0:
                upper = q3 + 1.5 * spread
                outliers = int((sample > upper).sum())
                if outliers:
                    insights.append({
                        "id": "outliers",
                        "tag": "Anomaly",
                        "title": f"{outliers:,} unusually high values",
                        "body": (
                            f"{outliers:,} records sit above {fmt(upper, metric_kind)} in {metric_name} — "
                            f"worth checking for bulk orders, data-entry errors or a whale segment."
                        ),
                        "chart": "spread",
                        "weight": 15,
                    })

    missing_total = int(df.isna().sum().sum())
    cells = max(1, df.shape[0] * df.shape[1])
    if missing_total > 0:
        worst = df.isna().mean().sort_values(ascending=False).head(2)
        worst_text = ", ".join(f"{pretty(c)} ({pct(float(v) * 100)})" for c, v in worst.items())
        insights.append({
            "id": "quality",
            "tag": "Data quality",
            "title": f"{pct(missing_total / cells * 100)} of cells are empty",
            "body": f"Most affected columns: {worst_text}. Empty cells are excluded from the calculations above.",
            "chart": None,
            "weight": 8,
        })

    insights.sort(key=lambda item: item.get("weight", 0), reverse=True)
    for item in insights:
        item.pop("weight", None)
    return insights[:6]


def _build_kpis(df, metric, metric_kind, how, monthly, growth, dims, top_table, time_col, notes) -> list[dict]:
    kpis: list[dict] = []
    spark = [round(float(v), 2) for v in monthly.tail(12).values] if not monthly.empty else []

    if metric:
        total = _aggregate(df[metric], "mean" if how == "mean" else how)
        label = f"{'Average' if how == 'mean' else 'Total'} {pretty(metric).lower()}"
        kpis.append({
            "id": "metric",
            "label": label,
            "display": fmt(total, metric_kind),
            "delta": None if growth is None else round(growth, 1),
            "delta_label": "vs prior 3 months" if growth is not None else None,
            "spark": spark,
            "format": metric_kind,
            "sub": f"across {len(df):,} records",
        })

    revenue_col = next((c for c in df.columns if "revenue" in c.lower() or "sales" in c.lower()), None)
    profit_col = next((c for c in df.columns if "profit" in c.lower()), None)
    if revenue_col and profit_col:
        revenue = float(df[revenue_col].sum())
        profit = float(df[profit_col].sum())
        if abs(revenue) > 1e-9:
            margin = profit / revenue * 100
            kpis.append({
                "id": "margin",
                "label": "Profit margin",
                "display": pct(margin),
                "delta": None,
                "delta_label": f"{fmt(profit, 'currency')} profit",
                "spark": [],
                "format": "percent",
                "sub": f"on {fmt(revenue, 'currency')} revenue",
            })
    elif metric and len(monthly) >= 1:
        kpis.append({
            "id": "avg",
            "label": f"Median {pretty(metric).lower()}",
            "display": fmt(_aggregate(df[metric], "median"), metric_kind),
            "delta": None,
            "delta_label": "per record",
            "spark": [],
            "format": metric_kind,
            "sub": f"{int(df[metric].notna().sum()):,} non-empty values",
        })

    kpis.append({
        "id": "records",
        "label": "Records analysed",
        "display": f"{len(df):,}",
        "delta": None,
        "delta_label": f"{df.shape[1]} columns",
        "spark": [],
        "format": "number",
        "sub": "fully profiled" if not notes else "see notes",
    })

    share = _top_share(top_table)
    if share:
        leader, leader_share, _, count = share
        kpis.append({
            "id": "leader",
            "label": f"Top {pretty(dims[0]).lower()} by {pretty(metric).lower()}" if metric else f"Top {pretty(dims[0]).lower()}",
            "display": leader if len(leader) <= 22 else leader[:21] + "…",
            "delta": None,
            "delta_label": f"{pct(leader_share)} of total",
            "spark": [],
            "format": "label",
            "sub": f"{count} groups compared",
        })
    elif time_col:
        series = df[time_col].dropna()
        kpis.append({
            "id": "span",
            "label": "Time span",
            "display": f"{series.min().strftime('%b %Y')} → {series.max().strftime('%b %Y')}",
            "delta": None,
            "delta_label": f"{(series.max() - series.min()).days:,} days",
            "spark": [],
            "format": "label",
            "sub": "chronological coverage",
        })

    return kpis[:4]


def _column_info(df: pd.DataFrame, kinds: dict[str, str]) -> list[dict]:
    info = []
    for column in df.columns:
        series = df[column]
        kind = kinds[column]
        unique = int(series.nunique(dropna=True))
        missing = int(series.isna().sum())
        item = {
            "name": column,
            "kind": kind,
            "missing": missing,
            "missing_pct": round(missing / max(1, len(df)) * 100, 1),
            "unique": unique,
        }
        if kind == "number":
            numeric = series.astype("float64")
            item["min"] = round(float(numeric.min()), 2) if numeric.notna().any() else None
            item["max"] = round(float(numeric.max()), 2) if numeric.notna().any() else None
            item["mean"] = round(float(numeric.mean()), 2) if numeric.notna().any() else None
            item["format"] = metric_format(column)
        elif kind in ("category", "boolean", "text"):
            counts = series.astype("string").value_counts().head(5)
            item["top"] = [{"value": clean_text(v), "count": int(c)} for v, c in counts.items()]
        elif kind == "date":
            dates = series.dropna()
            if not dates.empty:
                item["min"] = dates.min().strftime("%d %b %Y")
                item["max"] = dates.max().strftime("%d %b %Y")
        info.append(item)
    return info


def _preset_questions(metric, metric_kind, primary_dim, secondary_dim, time_col, numeric_cols) -> list[str]:
    questions: list[str] = []
    metric_name = pretty(metric).lower() if metric else None
    if primary_dim and metric_name:
        questions.append(f"Which {pretty(primary_dim).lower()} generates the most {metric_name}?")
    if time_col and metric_name:
        questions.append(f"How has {metric_name} trended month by month?")
    if secondary_dim and primary_dim and metric_name:
        questions.append(
            f"Break down {metric_name} by {pretty(secondary_dim).lower()} and find the weakest one."
        )
    if primary_dim:
        questions.append(f"What is the average {metric_name or 'record'} per {pretty(primary_dim).lower()}?")
    if len(numeric_cols) >= 2:
        questions.append(f"Is there a relationship between {pretty(numeric_cols[0]).lower()} and {pretty(numeric_cols[1]).lower()}?")
    questions.append("Give me a one-paragraph executive summary of this dataset.")
    return questions[:5]
