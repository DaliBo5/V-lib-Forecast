import json
from datetime import datetime, timezone
from pathlib import Path

from collector import collect

FIX = Path(__file__).parent / "fixtures"


def _load(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def test_parse_status_flattens_bike_types():
    ts = datetime(2026, 11, 11, 15, 0, tzinfo=timezone.utc)
    df = collect.parse_status(_load("station_status.json"), ts)
    assert len(df) == 2
    first = df.iloc[0]
    assert first["num_bikes_available"] == 5
    assert first["num_mechanical"] == 3 and first["num_ebike"] == 2
    # Repli sur les champs camelCase quand les champs snake_case manquent
    assert df.iloc[1]["num_bikes_available"] == 0
    assert df.iloc[1]["num_docks_available"] == 55


def test_parse_information():
    df = collect.parse_information(_load("station_information.json"))
    assert set(df.columns) >= {"station_id", "name", "lat", "lon", "capacity"}
    assert df["capacity"].tolist() == [35, 55]


def test_collect_once_writes_files(tmp_path, monkeypatch):
    payloads = {collect.STATUS_URL: _load("station_status.json"), collect.INFO_URL: _load("station_information.json")}
    monkeypatch.setattr(collect, "fetch_json", lambda url: payloads[url])
    out = collect.collect_once(tmp_path)
    assert out.exists() and out.suffixes == [".csv", ".gz"]
    assert (tmp_path / "stations.csv").exists()
