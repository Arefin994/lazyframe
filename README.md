# LazyFrame

LazyFrame gives you one lazy DataFrame API that runs on pandas, polars or DuckDB. You build a query, and nothing runs until you call `.run()`. The result is always a pandas DataFrame.

## Install

```bash
pip install LazyFrame              # pandas only
pip install "LazyFrame[polars]"    # adds polars, recommended for large data
pip install "LazyFrame[duckdb]"    # adds DuckDB
```

## Quick start

```python
from lazyframe import lf

df = lf.load({
    "age": [20, 30, 40],
    "country": ["BD", "US", "IN"],
    "income": [1000, 2000, 3000],
})

result = (
    df.filter(df.age > 18)
      .groupby("country")
      .agg({"income": "mean"})
      .sort("income", descending=True)
)

print(result.explain())
print(result.run())
```

`lf.load()` accepts a pandas DataFrame, a polars DataFrame, a pyarrow Table, or anything `pd.DataFrame()` accepts. To load a file, read it first: `lf.load(pd.read_csv("data.csv"))`.

## Filters

Compare columns with values or with each other. Combine conditions with `&`, `|` and `~`, and put each one in parentheses:

```python
df.filter((df.age > 18) & (df.country != "US"))
df.filter(~(df.income < df.age))
df.filter(df["income"] > 1000)   # use brackets if the name has spaces or matches a method
```

`and`, `or`, `not` and `18 < df.age < 65` raise a `TypeError`, because Python would drop part of the condition.

A filter placed after `.agg()` applies to the aggregated values, like `HAVING` in SQL.

## Aggregations

These work on every engine: `sum`, `mean`, `min`, `max`, `count`, `median`, `std`, `var`, `nunique`. The pandas engine also takes lists and functions, such as `{"income": ["min", "max"]}`.

Rows with a missing group key are dropped, as in pandas.

## Choosing an engine

`.run()` picks an engine from the number of rows and what is installed:

| Rows | Engine |
| --- | --- |
| under 100,000 | pandas |
| 100,000 or more | polars, if installed |
| 1,000,000 or more | DuckDB, if it is installed and polars is not |

It stays on pandas when a column type, comparison or aggregation might give a different answer elsewhere. `.explain()` prints the plan, the engine and the reason without running the query.

To choose the engine yourself, use `.run("pandas")`, `.run("polars")` or `.run("duckdb")`. If the engine is not installed, you get an `ImportError`.

## Development

```bash
pip install -e ".[dev,polars,duckdb]"
pytest
```
