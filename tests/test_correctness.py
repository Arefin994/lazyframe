"""Regression tests for 0.1.0 bugs, plus checks that every engine returns the same answer."""
import numpy as np
import pandas as pd
import pytest

from lazyframe import lf
from lazyframe.backends.pandas_backend import PandasBackend
from lazyframe.engine import selector

ENGINES = ["pandas", "polars", "duckdb"]


@pytest.fixture(params=ENGINES)
def engine(request):
    if request.param == "polars":
        pytest.importorskip("pyarrow")
    pytest.importorskip(request.param)
    return request.param


@pytest.fixture
def df():
    return lf.load({
        "age": [20, 30, 40, 17],
        "country": ["BD", "US", "IN", "US"],
        "income": [1000, 2000, 3000, 100],
    })


def messy(rows=500):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "k": rng.choice(["a", "b", "ü", None], rows),
        "K2 \"q\"": rng.integers(0, 4, rows),
        "i": rng.integers(-50, 50, rows),
        "x": np.where(rng.random(rows) < 0.2, np.nan, rng.normal(size=rows)),
        "flag": rng.random(rows) < 0.5,
        "when": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 90, rows), unit="D"),
    })


def test_filter_after_agg_sees_aggregated_values(df, engine):
    out = df.groupby("country").agg({"income": "sum"}).filter(df.income > 1500).run(engine)
    assert dict(zip(out["country"], out["income"])) == {"IN": 3000, "US": 2100}


def test_filter_before_agg_still_filters_rows(df, engine):
    out = df.filter(df.age > 18).sort("age").groupby("country").agg({"income": "sum"}).run(engine)
    assert dict(zip(out["country"], out["income"])) == {"BD": 1000, "IN": 3000, "US": 2000}


@pytest.mark.parametrize("make, ages", [
    (lambda d: d.age != 20, [30, 40, 17]),
    (lambda d: (d.age > 18) & (d.country == "US"), [30]),
    (lambda d: (d.age < 18) | (d.age > 35), [40, 17]),
    (lambda d: ~(d.age > 18), [17]),
    (lambda d: d.age > d.income, []),
    (lambda d: d["income"] >= d["age"], [20, 30, 40, 17]),
])
def test_conditions(df, engine, make, ages):
    assert list(df.filter(make(df)).run(engine)["age"]) == ages


def test_ambiguous_conditions_raise_instead_of_dropping_half(df):
    with pytest.raises(TypeError, match="&"):
        df.filter(18 < df.age < 30)
    with pytest.raises(TypeError, match="&"):
        df.filter((df.age > 25) and (df.income < 2500))
    with pytest.raises(TypeError, match="condition"):
        df.filter(True)


def test_misuse_has_clear_errors(df):
    with pytest.raises(AttributeError, match="agee"):
        df.agee
    with pytest.raises(KeyError, match="agee"):
        df["agee"]
    with pytest.raises(ValueError, match="agg"):
        df.groupby("country").run()
    with pytest.raises(ValueError, match="group key"):
        df.groupby("country").agg({"country": "count"}).run()
    with pytest.raises(TypeError, match="read_csv"):
        lf.load("data.csv")
    with pytest.raises(ValueError, match="Unknown strategy"):
        df.explain("spark")


def test_agg_without_groupby_keeps_column_names(df, engine):
    out = df.agg({"income": "sum", "age": "max"}).run(engine)
    assert out.to_dict("records") == [{"income": 6100, "age": 40}]


def test_run_does_not_expose_source_data(engine):
    source = pd.DataFrame({"a": [1, 2]})
    out = lf.load(source).run(engine)
    out.loc[0, "a"] = 99
    assert list(source["a"]) == [1, 2]


def test_loads_polars_frames():
    pytest.importorskip("pyarrow")
    pl = pytest.importorskip("polars")
    df = lf.load(pl.DataFrame({"a": [1, 2]}))
    assert list(df.filter(df.a > 1).run()["a"]) == [2]


def test_rare_text_in_a_mostly_empty_column(engine):
    values = [None] * 50_000
    values[12_345] = "rare"
    df = lf.load({"s": values})
    assert list(df.filter(df.s == "rare").run(engine)["s"]) == ["rare"]


QUERIES = {
    "no-op": lambda d: d,
    "select": lambda d: d.select(["x", "k"]),
    "null-aware ne": lambda d: d.filter(d.k != "a"),
    "null-aware not": lambda d: d.filter(~(d.x > 0)),
    "null compare": lambda d: d.filter((d.x > 0) | (d.k == "ü")),
    "bool": lambda d: d.filter(d.flag == True),  # noqa: E712
    "datetime": lambda d: d.filter(d.when >= pd.Timestamp("2024-02-01")),
    "numpy scalar": lambda d: d.filter(d.i > np.int64(3)),
    "empty": lambda d: d.filter(d.i > 1000).groupby("k").agg({"i": "sum"}),
    "ungrouped empty": lambda d: d.filter(d.i > 1000).agg({"i": "sum", "x": "mean"}),
    "sort nulls, ties": lambda d: d.sort("k"),
    "sort descending": lambda d: d.sort(["x", "i"], descending=True),
    "sort ties descending": lambda d: d.sort('K2 "q"', descending=True),
    "sort then filter": lambda d: d.sort("k").filter(d.i > 0).select(["k", "i"]),
    "two aggs": lambda d: (d.groupby(["k", 'K2 "q"']).agg({"i": "sum"})
                           .filter(d.i > 0).groupby("k").agg({"i": "max"})),
    **{f"agg {f}": (lambda d, f=f: d.groupby("k").agg({"i": f, "x": f}))
       for f in ["sum", "mean", "min", "max", "count", "median", "std", "var", "nunique"]},
    "single-row groups": lambda d: d.groupby(["i", "x"]).agg({'K2 "q"': "std"}),
    "string aggs": lambda d: d.groupby("i").agg({"k": "nunique", "when": "max"}),
}


@pytest.mark.parametrize("query", QUERIES.values(), ids=QUERIES.keys())
def test_engines_agree_with_pandas(query, engine):
    frame = lf.load(messy())
    expected = query(frame).run("pandas")
    actual = query(frame).run(engine)
    # Missing strings come back as None or NaN depending on the engine.
    pd.testing.assert_frame_equal(
        actual.where(actual.notna(), np.nan), expected.where(expected.notna(), np.nan),
        check_dtype=False)
    for col in expected:
        assert (pd.api.types.is_integer_dtype(actual[col])
                == pd.api.types.is_integer_dtype(expected[col])), col


def test_explain_does_not_execute(df, monkeypatch):
    monkeypatch.setattr(PandasBackend, "execute", lambda *a: pytest.fail("explain() ran the query"))
    text = df.filter(df.age > 18).explain()
    assert "Filter(age > 18)" in text
    assert "speedup" not in text  # 0.1.0 printed made-up numbers


@pytest.mark.parametrize("engine", ["polars", "duckdb"])
def test_named_engine_never_silently_becomes_pandas(df, engine, monkeypatch):
    monkeypatch.setattr(PandasBackend, "execute", lambda *a: pytest.fail("fell back to pandas"))
    pytest.importorskip(engine)
    assert len(df.run(engine)) == 4
    with pytest.raises(NotImplementedError, match="pandas"):
        df.groupby("country").agg({"income": ["min", "max"]}).run(engine)


def test_missing_engine(df, monkeypatch):
    monkeypatch.setattr(selector, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match=r"lazyframe\[polars\]"):
        df.run("polars")
    big = lf.load({"a": range(200_000)})
    assert "Backend chosen: pandas" in big.explain()
    assert any("pip install" in s for s in big.optimize())


def test_auto_falls_back_to_pandas_when_engines_could_differ():
    pytest.importorskip("pyarrow")
    pytest.importorskip("polars")
    n = 200_000
    big = lf.load({"a": range(n), "s": ["x", "y"] * (n // 2)})
    assert "Backend chosen: polars" in big.groupby("s").agg({"a": "sum"}).explain()
    for query in (
        big.groupby("s").agg({"a": lambda v: v.sum()}),
        big.groupby("a").agg({"s": "sum"}),
        big.filter(big.a == "1"),
    ):
        assert "Backend chosen: pandas" in query.explain()
    mixed = lf.load({"a": [1, "x"] * (n // 2)})
    assert "Backend chosen: pandas" in mixed.explain()
