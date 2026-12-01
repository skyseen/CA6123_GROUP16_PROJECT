"""A search result is not a buyer's choice. These examples run without OneMap credentials."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from hdb_advisor.market import CACHE_SCHEMA
from hdb_advisor.onemap import resolve_destination


@pytest.fixture
def empty_db(tmp_path):
    db = tmp_path / "hdb.db"
    with closing(sqlite3.connect(db)) as conn, conn:
        for statement in CACHE_SCHEMA:
            conn.execute(statement)
    return db


A = {"SEARCHVAL": "HARBOUR OFFICE", "ADDRESS": "1 SAMPLE ROAD",
     "LATITUDE": "1.30", "LONGITUDE": "103.80", "POSTAL": "111111"}
B = {"SEARCHVAL": "HARBOUR OFFICE", "ADDRESS": "2 SAMPLE ROAD",
     "LATITUDE": "1.32", "LONGITUDE": "103.82", "POSTAL": "222222"}


def map_with(*places):
    return SimpleNamespace(search=lambda text, max_pages=1: iter(places))


def test_two_distinct_places_are_offered_without_selecting_one(empty_db):
    result = resolve_destination(empty_db, "Harbour Office", map_with(A, B))

    assert result.status == "ambiguous"
    assert result.anchor_id is None
    assert sorted(c.address for c in result.candidates) == ["1 SAMPLE ROAD", "2 SAMPLE ROAD"]


def test_unconfirmed_search_does_not_cache_a_destination(empty_db):
    resolve_destination(empty_db, "Harbour Office", map_with(A, B))

    # No network client on the second lookup: a match could only come from the cache.
    again = resolve_destination(empty_db, "Harbour Office", None)
    assert again.status == "offline_unknown"
    assert again.anchor_id is None


def test_duplicate_only_keeps_the_unique_match(empty_db):
    same_a = {**A, "ADDRESS": " 1  sample road ", "LATITUDE": "1.3000"}
    result = resolve_destination(empty_db, "Harbour Office", map_with(A, same_a))
    assert (result.status, result.anchor_id) == ("matched", "DEST_111111")
    assert resolve_destination(empty_db, "Harbour Office", None).status == "cached"


def test_mixed_duplicates_keep_first_seen_order(empty_db):
    same_b = {**B, "ADDRESS": "2  sample road ", "LONGITUDE": "103.820"}
    result = resolve_destination(empty_db, "Harbour Office", map_with(B, A, same_b))
    assert result.status == "ambiguous"
    assert [(c.address, c.lat, c.lon) for c in result.candidates] == [
        ("2 SAMPLE ROAD", 1.32, 103.82), ("1 SAMPLE ROAD", 1.30, 103.80)]


def test_invalid_coordinates_do_not_hide_a_valid_candidate(empty_db):
    bad = {**B, "LATITUDE": "not a coordinate"}
    result = resolve_destination(empty_db, "Harbour Office", map_with(bad, A))
    assert (result.status, result.anchor_id) == ("matched", "DEST_111111")


def test_missing_address_does_not_merge_distinct_coordinates(empty_db):
    result = resolve_destination(empty_db, "Harbour Office", map_with({**A, "ADDRESS": None},
                                                                      {**B, "ADDRESS": None}))
    assert result.status == "ambiguous"
    assert [(c.lat, c.lon) for c in result.candidates] == [(1.30, 103.80), (1.32, 103.82)]


def test_exact_address_lookup_does_not_claim_its_shared_display_name(empty_db):
    # OneMap gives B a unique hit when searching by address; its name is shared with A.
    unique = resolve_destination(empty_db, "2 SAMPLE ROAD", map_with(B))
    assert unique.status == "matched"
    assert resolve_destination(empty_db, "2 SAMPLE ROAD", None).anchor_id == unique.anchor_id
    assert resolve_destination(empty_db, "Harbour Office", map_with(A, B)).status == "ambiguous"


@pytest.mark.parametrize("postal", ["", "111111"])
def test_two_unique_addresses_keep_distinct_endpoints_without_unique_postcodes(empty_db, postal):
    first = resolve_destination(empty_db, A["ADDRESS"], map_with({**A, "POSTAL": postal}))
    second = resolve_destination(empty_db, B["ADDRESS"], map_with({**B, "POSTAL": postal}))
    assert first.anchor_id and second.anchor_id and first.anchor_id != second.anchor_id
    assert resolve_destination(empty_db, A["ADDRESS"], None).anchor_id == first.anchor_id


@pytest.mark.parametrize("query", ["Harbour Office", "1 Sample Road"])
def test_unique_exact_name_or_address_wins_over_a_partial_hit(empty_db, query):
    other = {**B, "SEARCHVAL": "HARBOUR OFFICE ANNEX"}
    result = resolve_destination(empty_db, query, map_with(other, A))
    assert (result.status, result.address) == ("matched", A["ADDRESS"])


def test_postal_code_resolves_tenants_of_one_block_to_its_plain_address(empty_db):
    block = {**A, "BLK_NO": "1", "ROAD_NAME": "SAMPLE ROAD", "SEARCHVAL": "1 SAMPLE ROAD"}
    tenant = {**block, "SEARCHVAL": "TENANT", "ADDRESS": "1 SAMPLE ROAD TENANT", "LATITUDE": "1.3001"}
    found = resolve_destination(empty_db, "111111", map_with(B, tenant, block))
    assert (found.status, found.address, found.anchor_id) == ("matched", block["ADDRESS"], "DEST_111111")


@pytest.mark.parametrize("different", [{"BLK_NO": "2", "LATITUDE": "1.3002"}, {"LATITUDE": "1.32"}])
def test_shared_postal_is_not_evidence_for_two_different_buildings(empty_db, different):
    block = {**A, "BLK_NO": "1", "ROAD_NAME": "SAMPLE ROAD"}
    other = {**block, "ADDRESS": "OTHER ADDRESS", **different}
    found = resolve_destination(empty_db, "111111", map_with(block, other))
    assert found.status == "ambiguous" and len(found.candidates) == 2
    assert resolve_destination(empty_db, "111111", None).status == "offline_unknown"


def test_wrong_postal_does_not_match_a_lone_search_hit(empty_db):
    assert resolve_destination(empty_db, "333333", map_with(A)).status == "not_found"


def test_station_line_aliases_share_an_endpoint_but_a_nearby_office_does_not(empty_db):
    station = {**A, "SEARCHVAL": "HARBOUR MRT STATION (EW1 / NS2)"}
    line = {**station, "SEARCHVAL": "HARBOUR MRT STATION (EW1)", "LATITUDE": "1.3005"}
    office = {**B, "SEARCHVAL": "HARBOUR OFFICE", "LATITUDE": "1.3001", "LONGITUDE": "103.80"}
    found = resolve_destination(empty_db, "Harbour", map_with(line, office, station))
    assert found.status == "ambiguous"
    assert {(c.address, c.lat) for c in found.candidates} == {(A["ADDRESS"], 1.30), (B["ADDRESS"], 1.3001)}
    assert resolve_destination(empty_db, "Harbour", None).status == "offline_unknown"


def test_station_name_does_not_swallow_a_remote_same_name_station(empty_db):
    station = {**A, "SEARCHVAL": "HARBOUR MRT STATION (EW1)"}
    remote = {**B, "SEARCHVAL": "HARBOUR MRT STATION (NS2)"}
    result = resolve_destination(empty_db, "Harbour MRT", map_with(station, remote))
    assert result.status == "ambiguous" and len(result.candidates) == 2


def test_plain_station_is_preferred_over_its_line_specific_record(empty_db):
    station = {**A, "SEARCHVAL": "HARBOUR MRT STATION"}
    line = {**station, "SEARCHVAL": "HARBOUR MRT STATION (EW1)", "LATITUDE": "1.3001"}
    result = resolve_destination(empty_db, "Harbour MRT", map_with(line, station))
    assert (result.status, result.label) == ("matched", "Harbour MRT Station")


def test_station_search_does_not_cache_a_lone_exit_as_the_station(empty_db):
    exit_a = {**A, "SEARCHVAL": "HARBOUR MRT STATION EXIT A"}
    found = resolve_destination(empty_db, "Harbour MRT", map_with(exit_a))
    assert found.status == "not_found"
    assert resolve_destination(empty_db, "Harbour MRT", None).status == "offline_unknown"


def test_missing_named_exit_does_not_fall_back_to_the_station(empty_db):
    station = {**A, "SEARCHVAL": "HARBOUR MRT STATION (EW1)"}
    assert resolve_destination(empty_db, "Harbour MRT Exit B", map_with(station)).status == "not_found"
    assert resolve_destination(empty_db, "Harbour MRT Exit B", None).status == "offline_unknown"


@pytest.mark.parametrize(("query", "endpoint"), [
    ("City Hall MRT", "CITY HALL MRT STATION"),
    ("City Hall MRT Station Exit B", "CITY HALL MRT STATION EXIT B"),
    ("City Hall Exit B", "CITY HALL MRT STATION EXIT B"),
])
def test_recorded_city_hall_station_and_its_exits(empty_db, query, endpoint):
    records = json.loads((Path(__file__).parent / "fixtures" / "onemap_city_hall.json").read_text())["records"]
    target = next(row for row in records if row["SEARCHVAL"] == endpoint)
    found = resolve_destination(empty_db, query, map_with(*reversed(records)))
    assert found.status == "matched"
    with closing(sqlite3.connect(empty_db)) as conn:
        point = conn.execute("SELECT lat, lon FROM anchors WHERE anchor_id=?", (found.anchor_id,)).fetchone()
    assert point == (float(target["LATITUDE"]), float(target["LONGITUDE"]))
    assert resolve_destination(empty_db, query, None).anchor_id == found.anchor_id
