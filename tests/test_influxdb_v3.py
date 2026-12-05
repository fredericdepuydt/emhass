import asyncio
import logging
from unittest.mock import AsyncMock

import pandas as pd
import pytest

from emhass.retrieve_hass import RetrieveHass


def reader(conf):
    return RetrieveHass(
        "http://localhost:8123",
        "",
        pd.Timedelta(minutes=30),
        "UTC",
        conf,
        {},
        logging.getLogger(__name__),
    )


@pytest.mark.parametrize("version,method", [(None, "v1"), ("v1", "v1"), ("v3", "v3")])
def test_version_dispatch(version, method):
    config = {"use_influxdb": True}
    if version is not None:
        config["influxdb_version"] = version
    obj = reader({"retrieve_hass_conf": config})
    obj._get_data_influxdb_off_loop = AsyncMock(return_value=True)
    obj._get_data_influxdb_v3 = AsyncMock(return_value=True)
    assert asyncio.run(obj.get_data(pd.date_range("2020-01-01", periods=1), ["sensor.a"]))
    selected = obj._get_data_influxdb_v3 if method == "v3" else obj._get_data_influxdb_off_loop
    selected.assert_awaited_once()


@pytest.mark.parametrize("version", [1, 3, "1", "3", "V3", True, None, []])
def test_invalid_version_fails_closed(version):
    obj = reader({"retrieve_hass_conf": {"use_influxdb": True, "influxdb_version": version}})
    obj._get_data_influxdb_off_loop = AsyncMock()
    obj._get_data_influxdb_v3 = AsyncMock()
    obj._get_data_rest_api = AsyncMock()
    assert not asyncio.run(obj.get_data(pd.date_range("2020-01-01", periods=1), ["sensor.a"]))
    obj._get_data_influxdb_off_loop.assert_not_awaited()
    obj._get_data_influxdb_v3.assert_not_awaited()
    obj._get_data_rest_api.assert_not_awaited()


def test_disabled_ignores_invalid_version():
    obj = reader({"retrieve_hass_conf": {"use_influxdb": False, "influxdb_version": "bad"}})
    obj._get_data_rest_api = AsyncMock(return_value=True)
    assert asyncio.run(obj.get_data(pd.date_range("2020-01-01", periods=1), ["sensor.a"]))


def test_v3_queries_domains_and_aggregates(monkeypatch):
    import orjson

    import emhass.retrieve_hass as module

    calls = []

    class Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    class Session:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def post(self, url, **kwargs):
            calls.append((url, kwargs))
            return Response()

    async def read(response, limit):
        query = calls[-1][1]["json"]["q"]
        if "information_schema" in query:
            return orjson.dumps(
                [{"table_name": "W", "column_name": c} for c in ("entity_id", "domain", "value")]
            )
        if "LIMIT 1" in query and "LIMIT 100001" not in query:
            return orjson.dumps([{"entity_id": "same"}])
        return orjson.dumps(
            [
                {"time": "2020-01-01T00:01:00Z", "value": 2},
                {"time": "2020-01-01T00:02:00Z", "value": 4},
                {"time": "2020-01-01T01:00:00Z", "value": 8},
            ]
        )

    monkeypatch.setattr(module.aiohttp, "ClientSession", Session)
    monkeypatch.setattr(module, "read_bounded", read)
    obj = reader(
        {
            "retrieve_hass_conf": {
                "use_influxdb": True,
                "influxdb_version": "v3",
                "influxdb_password": "token",
            }
        }
    )
    assert asyncio.run(
        obj.get_data(
            pd.date_range("2020-01-01", periods=1, tz="Europe/Paris"), ["input_number.same"]
        )
    )
    data_queries = [c[1]["json"]["q"] for c in calls if "LIMIT 100001" in c[1]["json"]["q"]]
    assert all("\"domain\" = 'input_number'" in q for q in data_queries)
    assert all("+00:00Z" not in q for q in data_queries)
    assert calls[0][1]["headers"] == {"Authorization": "Bearer token"}
    assert calls[0][1]["allow_redirects"] is False
    assert obj.df_final.loc[pd.Timestamp("2020-01-01T00:00:00Z"), "input_number.same"] == 3
    assert obj.df_final.loc[pd.Timestamp("2020-01-01T00:30:00Z"), "input_number.same"] == 3


def mock_v3(monkeypatch, handler):
    import orjson

    import emhass.retrieve_hass as module

    calls = []

    class Response:
        def __init__(self, status, body):
            self.status, self.body = status, body

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    class Session:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def post(self, url, **kwargs):
            sql = kwargs["json"]["q"]
            calls.append(sql)
            status, body = handler(sql)
            return Response(
                status, body if isinstance(body, bytes) or body is None else orjson.dumps(body)
            )

    async def read(response, limit):
        return response.body

    monkeypatch.setattr(module.aiohttp, "ClientSession", Session)
    monkeypatch.setattr(module, "read_bounded", read)
    obj = reader({"retrieve_hass_conf": {"use_influxdb": True, "influxdb_version": "v3"}})
    obj._get_data_rest_api = AsyncMock()
    obj._get_data_influxdb_off_loop = AsyncMock()
    obj.get_data_victoriametrics = AsyncMock()
    return obj, calls


def metadata(table="W", domain=True):
    columns = ["entity_id", "value"] + (["domain"] if domain else [])
    return [{"table_name": table, "column_name": col} for col in columns]


@pytest.mark.parametrize(
    "status,body",
    [(500, b"error"), (302, b""), (200, b"{"), (200, None), (200, {"error": "failed"})],
)
def test_v3_query_errors_never_fall_back(monkeypatch, status, body):
    obj, _ = mock_v3(monkeypatch, lambda sql: (status, body))
    assert not asyncio.run(obj.get_data(pd.date_range("2020-01-01", periods=1), ["sensor.a"]))
    obj._get_data_rest_api.assert_not_awaited()
    obj._get_data_influxdb_off_loop.assert_not_awaited()
    obj.get_data_victoriametrics.assert_not_awaited()


def test_v3_metadata_skips_unrelated_tables_and_escapes_identifiers(monkeypatch):
    def respond(sql):
        if "information_schema" in sql:
            return 200, metadata('odd"table') + [{"table_name": "unrelated", "column_name": "time"}]
        if "LIMIT 100001" in sql:
            return 200, [{"time": "2020-01-01T00:00:00Z", "value": 5}]
        return 200, [{"entity_id": "a'b"}]

    obj, calls = mock_v3(monkeypatch, respond)
    assert asyncio.run(obj.get_data(pd.date_range("2020-01-01", periods=1), ["sensor.a'b"]))
    assert "table_schema = 'iox'" in calls[0]
    assert all('"unrelated"' not in sql for sql in calls)
    assert any('"odd""table"' in sql and "'a''b'" in sql for sql in calls)


def test_v3_invalid_metadata_fails(monkeypatch):
    obj, calls = mock_v3(monkeypatch, lambda sql: (200, [{"table_name": "W"}]))
    assert not asyncio.run(obj.get_data(pd.date_range("2020-01-01", periods=1), ["sensor.a"]))
    assert len(calls) == 1
    obj._get_data_rest_api.assert_not_awaited()


def test_v3_daily_batch_boundary_weighted_mean(monkeypatch):
    def respond(sql):
        if "information_schema" in sql:
            return 200, metadata()
        if "LIMIT 100001" not in sql:
            return 200, [{"entity_id": "a"}]
        if "2020-01-01T00:00:00Z" in sql:
            return 200, [{"time": "2020-01-01T23:50:00Z", "value": 2}]
        return 200, [
            {"time": "2020-01-02T00:05:00Z", "value": 4},
            {"time": "2020-01-02T00:10:00Z", "value": 6},
        ]

    obj, calls = mock_v3(monkeypatch, respond)
    obj.freq = pd.Timedelta(minutes=50)
    assert asyncio.run(obj.get_data(pd.date_range("2020-01-01", periods=2), ["sensor.a"]))
    queries = [sql for sql in calls if "LIMIT 100001" in sql]
    assert len(queries) == 2
    assert "< '2020-01-02T00:00:00Z'" in queries[0]
    assert ">= '2020-01-02T00:00:00Z'" in queries[1]
    assert obj.df_final.loc[pd.Timestamp("2020-01-01T23:40:00Z"), "sensor.a"] == 4


def test_v3_expression_across_dst_fold(monkeypatch):
    def respond(sql):
        if "information_schema" in sql:
            return 200, metadata()
        if "LIMIT 100001" not in sql:
            return 200, [{"entity_id": "a"}]
        value = 5 if "'a'" in sql else 2
        return 200, [
            {"time": "2020-10-25T00:00:00Z", "value": value},
            {"time": "2020-10-25T01:00:00Z", "value": value + 1},
        ]

    obj, _ = mock_v3(monkeypatch, respond)
    expression = "{{'sensor.a' - 'sensor.b'}}"
    days = pd.date_range("2020-10-25", periods=1, tz="Europe/Paris")
    assert asyncio.run(obj.get_data(days, [expression]))
    assert obj.df_final.loc[pd.Timestamp("2020-10-25T00:00:00Z"), expression] == 3
    assert obj.df_final.loc[pd.Timestamp("2020-10-25T01:00:00Z"), expression] == 3
