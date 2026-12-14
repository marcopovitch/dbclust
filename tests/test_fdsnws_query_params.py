"""fdsnws event query: lists, short names, unknown parameters (audit 2026-12-12, #16).

eventtype=a,b was compared as one type (204), minlat=48 was ignored by
FastAPI (whole catalogue returned), contributor/updatedafter were accepted
and ignored (silent superset).
"""
import inspect
import json
import logging
import sqlite3
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from starlette.datastructures import QueryParams

from fdsnws.server import create_app, event_type_condition, resolve_query_aliases

logging.disable(logging.WARNING)

EVENTS = [
    ("ev1", "2014-07-09T01:00:00", 45.0, "earthquake"),
    ("ev2", "2014-07-09T02:00:00", 48.0, "quarry blast"),
    ("ev3", "2014-07-09T03:00:00", 48.5, "explosion"),
]


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "events.db"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE event_coordinates (event_id TEXT, time TEXT, latitude REAL, "
            "longitude REAL, depth_km REAL, magnitude REAL, magnitude_type TEXT, "
            "event_type TEXT, geometry BLOB)"
        )
        conn.executemany(
            "INSERT INTO event_coordinates VALUES (?, ?, ?, 7.0, 5.0, 1.0, 'ML', ?, NULL)",
            EVENTS,
        )
    return str(path)


FLOATS = {"minlatitude", "maxlatitude", "minmagnitude", "maxmagnitude"}


def _query(db_path, query_string):
    """Call the route as FastAPI would: declared names parsed into arguments,
    the raw query string in request.query_params. Returns (status, event ids)."""
    app = create_app(db_path)
    route = next(r for r in app.routes if getattr(r, "path", "") == "/fdsnws/event/1/query")
    signature = inspect.signature(route.endpoint).parameters
    kwargs = {
        name: getattr(p.default, "default", p.default)
        for name, p in signature.items()
        if name != "request"
    }
    query = QueryParams(query_string)
    for name, value in query.multi_items():
        if name in kwargs:
            kwargs[name] = float(value) if name in FLOATS else value
    kwargs["format"] = "json"
    try:
        resp = route.endpoint(request=SimpleNamespace(query_params=query), **kwargs)
    except HTTPException as e:
        return e.status_code, e.detail
    if resp.status_code == 204:
        return 204, []
    return resp.status_code, sorted(e["event_id"] for e in json.loads(resp.body)["events"])


@pytest.mark.parametrize(
    "query, expected",
    [
        ("eventtype=earthquake", ["ev1"]),
        ("eventtype=earthquake,explosion", ["ev1", "ev3"]),
        ("eventtype=earthquake, explosion", ["ev1", "ev3"]),
        ("eventtype=*blast", ["ev2"]),
        ("eventtype=ex?losion,quarry*", ["ev2", "ev3"]),
        ("eventtype=landslide", []),
        ("minlatitude=48", ["ev2", "ev3"]),
        ("minlat=48", ["ev2", "ev3"]),
        ("maxlat=47&start=2014-07-09T00:30:00", ["ev1"]),
        ("includeallorigins=true&includecomments=true&formatted=true", ["ev1", "ev2", "ev3"]),
    ],
)
def test_query_filters(db_path, query, expected):
    status, ids = _query(db_path, query)
    assert ids == expected
    assert status == (200 if expected else 204)


@pytest.mark.parametrize(
    "query, message",
    [
        ("minlatt=48", "Unknown parameter(s): minlatt"),
        ("minlat=48&minlatitude=47", "minlat and minlatitude"),
        ("minlat=north", "Invalid minlat"),
        ("updatedafter=2030-01-01", "updatedafter is not supported"),
        ("contributor=RENASS", "contributor is not supported"),
        ("eventtype=,", "Invalid eventtype"),
    ],
)
def test_query_rejects(db_path, query, message):
    status, detail = _query(db_path, query)
    assert status == 400
    assert message in detail


def test_like_pattern_escapes_sql_wildcards():
    condition, params = event_type_condition("a_b%*")
    assert condition == "(event_type LIKE ? ESCAPE '\\')"
    assert params == ["a\\_b\\%%"]


def test_aliases_without_request_are_noop():
    assert resolve_query_aliases([("format", "json")], {"format"}) == {}
