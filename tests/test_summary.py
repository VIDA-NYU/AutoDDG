"""Statistical profiler (autoddg.profiling.summary)

Each test names the upstream output it replaces (AutoDDG 0.1.2, profiling with datamart).
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest
from profiler.core import RANDOM_SEED

from autoddg.profiling import profile_dataset, profile_metadata, summarize
from autoddg.profiling.summary import _date


def column_line(text: str) -> str:
    """The first column's line: after the opening sentence and the rows line"""
    return text.splitlines()[2]


def test_range_does_not_start_at_zero():
    # was "Coverage spans from 0 to 51.69"
    line = column_line(profile_dataset(pd.DataFrame({"lat": np.linspace(40.50, 51.87, 500)}))[0])
    assert "Minimum 40.5, maximum 51.87." in line
    assert " 0 to" not in line


def test_negative_values_do_not_end_at_zero():
    # was "Coverage spans from -49.25 to 0"
    line = column_line(profile_dataset(pd.DataFrame({"v": np.linspace(-50, -3, 500)}))[0])
    assert "Minimum -50, maximum -3." in line


def test_outlier_is_kept_in_the_extremes():
    # was "Coverage spans from 0 to 98.0": datamart's clusters drop the 10000
    line = column_line(profile_dataset(pd.DataFrame({"v": list(range(1, 101)) + [10000]}))[0])
    assert "Minimum 1, maximum 10000." in line
    assert "Main value ranges:" in line


def test_dates_are_utc_and_span_the_whole_column():
    # was "covering from 2000-01-06 to 2000-12-24" (clusters, shifted by the local time zone)
    daily = pd.date_range("2000-01-01", "2000-12-31", freq="D").strftime("%Y-%m-%d")
    assert "from 2000-01-01 to 2000-12-31" in profile_dataset(pd.DataFrame({"d": daily}))[1]
    yearly = pd.date_range("1990-01-01", "2020-01-01", freq="YS").strftime("%Y-%m-%d")
    assert "from 1990-01-01 to 2020-01-01" in profile_dataset(pd.DataFrame({"d": yearly}))[1]


def test_year_columns_get_their_years():
    # atlas-profiler types a "year" column of bare years as a date but can't parse "2001"
    frame = pd.DataFrame({"pillar": ["a", "b"] * 23, "year": sorted(list(range(2001, 2024)) * 2)})
    metadata = profile_metadata(frame)
    year = metadata["columns"][1]
    if "http://schema.org/DateTime" in year["semantic_types"]:
        assert pd.Timestamp(year["earliest"], unit="s").year == 2001
        assert pd.Timestamp(year["latest"], unit="s").year == 2023
        assert "from 2001-01-01 to 2023-01-01" in summarize(metadata)[1]
    else:  # numeric: its extremes are the years
        assert (year["minimum"], year["maximum"]) == (2001, 2023)


def test_computed_fields_are_reported():
    # missing-value ratio, mean, standard deviation and semantic types were computed but dropped
    line = column_line(profile_dataset(pd.DataFrame({"v": [5.0] * 70 + [None] * 30}))[0])
    assert "Missing values: 30.0%." in line
    assert "Mean 5, standard deviation 0." in line
    dates = pd.DataFrame({"d": [f"2020-01-0{i}" for i in range(1, 10)]})
    assert "Semantic types: DateTime." in column_line(profile_dataset(dates)[0])


def test_integer_column_names():
    # was AttributeError: 'int' object has no attribute 'lower' (a headerless sheet's columns)
    frame = pd.DataFrame([[1, "a"], [2, "b"], [3, "c"]])
    assert "Minimum 1, maximum 3." in profile_dataset(frame)[0]


def wide_frame(rows: int, columns: int = 100) -> pd.DataFrame:
    """Over atlas-profiler's two million values when rows * columns exceeds them"""
    return pd.DataFrame(
        np.arange(rows, dtype=float)[:, None] + np.arange(columns),
        columns=[f"c{i}" for i in range(columns)],
    )


def test_large_frame_is_sampled():
    metadata = profile_metadata(wide_frame(21_000))
    assert metadata["nb_rows"] == 21_000
    assert metadata["sampled"] and metadata["nb_profiled_rows"] < 21_000
    assert "profiled a random sample of" in summarize(metadata)[0]
    small = profile_metadata(pd.DataFrame({"v": [1, 2, 3]}))
    assert small["nb_rows"] == 3 and not small["sampled"]
    assert "Rows: 3 (all rows profiled). Columns: 1." in summarize(small)[0]


def test_extremes_and_missing_values_cover_every_row_of_a_sampled_frame():
    frame = wide_frame(21_000)
    days = pd.Timestamp("2000-01-01") + pd.to_timedelta(np.arange(len(frame)) % 3650, unit="D")
    frame["d"] = days.strftime("%Y-%m-%d")
    # The sampled rows depend only on the row count and the profiled row count, not on the values,
    # so a first run gives the rows left out of the sample
    profiled = profile_metadata(frame)["nb_profiled_rows"]
    in_sample = set(frame.sample(profiled, random_state=RANDOM_SEED).index)
    left_out = [row for row in frame.index if row not in in_sample]
    big, early = left_out[-1], left_out[0]
    frame.loc[big, "c0"] = 1e9
    frame.loc[early, "d"] = "1950-06-15"
    frame.loc[:2099, "c1"] = np.nan  # 10% missing
    metadata = profile_metadata(frame)
    assert metadata["sampled"] and metadata["nb_profiled_rows"] == profiled
    assert big not in in_sample and early not in in_sample
    assert metadata["columns"][0]["maximum"] == 1e9
    assert metadata["columns"][1]["missing_values_ratio"] == pytest.approx(0.1)
    dates = metadata["columns"][-1]
    assert _date(dates["earliest"]) == "1950-06-15"


def test_dates_in_mixed_formats_fall_back_to_the_profiled_rows():
    dates = ["2001-02-03", "March 4, 2002", "2003/05/06", "7 June 2004"] * 5
    assert "from 2001-02-03 to 2004-06-07" in profile_dataset(pd.DataFrame({"d": dates}))[1]


def test_caller_sampled_rows_are_marked():
    metadata = profile_metadata(pd.DataFrame({"v": [1, 2, 3]}), nb_rows=300)
    assert metadata["nb_rows"] == 300 and metadata["sampled"]


def test_index_turned_into_columns_as_atlas_profiler_does():
    # a header shorter than its rows: pandas reads the extra leading fields as an index, which
    # atlas-profiler turns into columns; the extremes must follow the same columns
    rows = ["a,b"] + [f"{i},{i % 7},{i * 2},{i * 3}" for i in range(2000)]
    frame = pd.read_csv(io.StringIO("\n".join(rows)))
    metadata = profile_metadata(frame)
    assert len(metadata["columns"]) == 4
    assert metadata["columns"][-1]["maximum"] == 1999 * 3
    big = pd.concat([frame] * 300)  # over two million values, so sampled; not a row-number index
    sampled = profile_metadata(big)
    assert sampled["sampled"] and len(sampled["columns"]) == 4


def test_date_formats_timestamps_before_1970_in_utc():
    # datetime.fromtimestamp raises OSError for negative timestamps on Windows
    assert _date(-616_896_000) == "1950-06-15"
    assert _date(0) == "1970-01-01"
    assert _date(1_700_000_000.5) == "2023-11-14"
