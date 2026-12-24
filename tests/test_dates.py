from datetime import date

import pytest

from descan import dates as D


@pytest.mark.parametrize(
    ("text", "first", "last"),
    [
        ("1994-08-28", date(1994, 8, 28), date(1994, 8, 28)),
        ("1996-02", date(1996, 2, 1), date(1996, 2, 29)),
        ("1994-XX-XX", date(1994, 1, 1), date(1994, 12, 31)),
        ("199x", date(1990, 1, 1), date(1999, 12, 31)),
        ("1993/1996-03", date(1993, 1, 1), date(1996, 3, 31)),
    ],
)
def test_parse_date(text, first, last):
    assert D.parse_date(text) == (first, last)


@pytest.mark.parametrize(
    "text",
    ["", "94", "1994-13", "1995-02-29", "1994-XX-05", "199X-05", "1996/1993", "0000"],
)
def test_parse_date_rejects(text):
    assert D.parse_date(text) is None


@pytest.mark.parametrize(
    ("text", "name", "exact"),
    [
        ("1994-08-28", "1994-08-28", "1994-08-28"),
        ("1994-08", "1994-08-XX", "1994-08-XX"),
        ("1994-06/1994-08", "1994-XX-XX", "1994-06-01/1994-08-31"),
        ("1993/1996", "199X-XX-XX", "1993/1996"),
        ("1989/1991", "XXXX-XX-XX", "1989/1991"),
    ],
)
def test_filename_and_lossless_forms(text, name, exact):
    span = D.parse_date(text)
    assert D.filename_date(span) == name
    assert D.format_range(span) == exact
    assert D.parse_date(exact) == span
