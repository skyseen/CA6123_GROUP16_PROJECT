"""Real graph + temporary SQLite, with only the external OneMap service replaced."""
from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from hdb_advisor.graph import Settings, build_graph, prepare_turn
from hdb_advisor.market import ingest_csv, singapore_today
from hdb_advisor.onemap import resolve_destination


@pytest.fixture
def journey(tmp_path):
    csv = tmp_path / "sales.csv"
    csv.write_text("month,town,flat_type,block,street_name,storey_range,floor_area_sqm,flat_model,"
                   "lease_commence_date,remaining_lease,resale_price\n"
                   f"{singapore_today():%Y-%m},TAMPINES,4 ROOM,10,SAMPLE RD,04 TO 06,92,MODEL A,1990,63 years,500000\n")
    db = tmp_path / "hdb.db"
    ingest_csv(db, csv)
    calls = []
    def search(query, **_):
        if query.startswith("10 SAMPLE"):
            return [{"BLK_NO": "10", "ROAD_NAME": "SAMPLE ROAD", "ADDRESS": "10 SAMPLE ROAD",
                     "POSTAL": "123456", "LATITUDE": "1.34", "LONGITUDE": "103.80"}]
        # Both branches of the same organisation have the same display name.
        return [{"SEARCHVAL": "HARBOUR OFFICE", "ADDRESS": addr, "POSTAL": "",
                 "LATITUDE": lat, "LONGITUDE": lon}
                for addr, lat, lon in [("1 SAMPLE ROAD", 1.30, 103.80), ("2 SAMPLE ROAD", 1.32, 103.82)]]
    def transit(start, end, day):
        calls.append(end)
        return 37 * 60
    client = SimpleNamespace(search=search, transit=transit)
    graph = build_graph(Settings(db, onemap=client), InMemorySaver())
    return graph, db, calls, client


def awaiting_choice(journey, *, edit=False, thread="test/destination-choice"):
    graph, _, calls, _ = journey
    prior_calls = len(calls)
    config = {"configurable": {"thread_id": thread}}
    brief = "4-room under 600k" + ("" if edit else ", commute to Harbour Office within 45 min")
    state = graph.invoke(prepare_turn(brief), config)
    assert state["__interrupt__"][0].value["type"] == "confirm_plan"
    decision = {"action": "edit", "changes": {"destination": "Harbour Office"}} if edit else {"action": "approve"}
    state = graph.invoke(Command(resume=decision), config)
    assert state.get("__interrupt__"), "An ambiguous destination must pause before research runs"
    gate = state["__interrupt__"][0].value
    assert gate["type"] == "choose_destination" and len(calls) == prior_calls and not state["market"]
    assert [c["address"] for c in gate["candidates"]] == ["1 SAMPLE ROAD", "2 SAMPLE ROAD"]
    return config, gate


@pytest.mark.parametrize("edit", [False, True], ids=["original-brief", "edited-at-plan"])
def test_second_address_reaches_route_tool_and_report(journey, edit):
    graph, db, calls, client = journey
    cfg, gate = awaiting_choice(journey, edit=edit)
    key = gate["candidates"][1]["id"]
    # The client submits only the choice. The graph resolves it against its saved candidate list.
    done = graph.invoke(Command(resume={"action": "select", "id": key}), cfg)
    assert calls == [(1.32, 103.82)]
    assert done["profile"]["anchor_id"] == done["routes"][0]["anchor_id"]
    assert done["routes"][0]["duration_min"] == 37
    assert "2 sample road" in done["canonical_report"].lower()
    assert not resolve_destination(db, "Harbour Office", None).anchor_id
    assert resolve_destination(db, "Harbour Office", client).status == "ambiguous"


@pytest.mark.parametrize("reply", [{"action": "cancel"}, {"action": "select", "id": "not-in-this-list"}])
def test_no_valid_choice_means_no_research_or_cached_alias(journey, reply):
    graph, db, calls, _ = journey
    cfg, _ = awaiting_choice(journey)
    done = graph.invoke(Command(resume=reply), cfg)
    assert done["cancelled"] and not calls and not done["canonical_report"]
    assert not resolve_destination(db, "Harbour Office", None).anchor_id


def test_two_buyers_can_choose_different_addresses_in_the_same_database(journey):
    graph, _, calls, _ = journey
    for thread, pick in [("buyer1/thread", 1), ("buyer2/thread", 0)]:
        cfg, gate = awaiting_choice(journey, thread=thread)
        graph.invoke(Command(resume={"action": "select", "id": gate["candidates"][pick]["id"]}), cfg)
    assert calls == [(1.32, 103.82), (1.30, 103.80)]


def test_follow_up_keeps_the_confirmed_address_until_destination_changes(journey):
    graph, db, _, client = journey
    cfg, gate = awaiting_choice(journey)
    choice = gate["candidates"][1]["id"]
    original = graph.invoke(Command(resume={"action": "select", "id": choice}), cfg)
    searches = []
    search = client.search
    def track(query, **kwargs):
        searches.append(query)
        return search(query, **kwargs)
    client.search = track
    follow = graph.invoke(prepare_turn("What about Woodlands instead?", refine=True), cfg)
    assert follow["__interrupt__"][0].value["type"] == "confirm_plan"
    done = graph.invoke(Command(resume={"action": "approve"}), cfg)
    assert not done.get("__interrupt__"), "Changing towns must not ask for the same destination twice"
    assert done["destination"] == original["destination"]
    assert done["profile"]["anchor_id"] == choice and "route" in done["plan"]
    assert not any("harbour office" in q.lower() for q in searches)
    assert resolve_destination(db, "Harbour Office", None).anchor_id is None

    graph.invoke(prepare_turn("Change the commute.", refine=True), cfg)
    changed = graph.invoke(Command(resume={"action": "edit", "changes": {"destination": "Other Office"}}), cfg)
    assert changed["__interrupt__"][0].value["type"] == "choose_destination"
    assert changed["destination"]["query"] == "Other Office" and not changed["profile"]["anchor_id"]


def test_clearing_the_commute_discards_the_previous_choice(journey):
    graph, _, _, _ = journey
    cfg, gate = awaiting_choice(journey)
    graph.invoke(Command(resume={"action": "select", "id": gate["candidates"][1]["id"]}), cfg)
    graph.invoke(prepare_turn("Update my filters.", refine=True, updates={"destination": None}), cfg)
    cleared = graph.invoke(Command(resume={"action": "approve"}), cfg)
    assert not cleared["profile"]["anchor_id"] and "route" not in cleared["plan"]
    graph.invoke(prepare_turn("Add the commute again.", refine=True, updates={"destination": "Harbour Office"}), cfg)
    again = graph.invoke(Command(resume={"action": "approve"}), cfg)
    assert again["__interrupt__"][0].value["type"] == "choose_destination"


def test_cli_never_selects_first_automatically(monkeypatch, capsys):
    from hdb_advisor.__main__ import decision_for
    gate = {"type": "choose_destination", "query": "Harbour Office", "options": ["select", "cancel"],
            "candidates": [{"id": k, "label": "Office", "address": k, "lat": 1.3, "lon": 103.8}
                           for k in ["A", "B"]]}
    assert decision_for(gate, auto=True) == {"action": "cancel"}
    assert "multiple" in capsys.readouterr().err
    answers = iter(["2"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert decision_for(gate, auto=False) == {"action": "select", "id": "B"}


def test_cli_continues_the_selected_destination_on_the_same_thread(journey, tmp_path, monkeypatch):
    import sys
    from dataclasses import replace
    from langgraph.checkpoint.sqlite import SqliteSaver
    from hdb_advisor import __main__ as cli

    _, db, _, client = journey
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "index_rules", lambda _: None)
    monkeypatch.setattr(cli, "build_graph", lambda settings, *rest:
                        build_graph(replace(settings, onemap=client, log=None), *rest))
    args = ["advisor", "--offline", "--db", str(db), "--session-dir", str(tmp_path), "--thread", "same"]
    answers = iter(["approve", "n", "2"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr(sys, "argv", [*args, "4-room under 600k, commute to Harbour Office within 45 min"])
    assert cli.main() == 0
    monkeypatch.setattr(sys, "argv", [*args, "--auto", "What about Woodlands instead?"])
    assert cli.main() == 0
    with SqliteSaver.from_conn_string(str(tmp_path / "ckpt.db")) as saver:
        graph = build_graph(Settings(db), saver)
        state = graph.get_state({"configurable": {"thread_id": "local/same"}}).values
    assert state["profile"]["towns"] == ["WOODLANDS"]
    assert state["destination"].get("address") == "2 SAMPLE ROAD" and "route" in state["plan"]


def test_report_does_not_describe_multiple_matches_as_no_matches():
    from hdb_advisor.report import render_report
    report = render_report({"destination": {"query": "Harbour Office", "status": "ambiguous"}})
    assert "multiple" in report.lower() and "not found" not in report.lower()


def test_streamlit_requires_a_choice_then_uses_b(journey, monkeypatch):
    from dataclasses import replace
    from pathlib import Path
    st = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from hdb_advisor import graph as graph_module, policy

    _, db, calls, client = journey
    monkeypatch.setenv("HDB_DATA_DIR", str(db.parent))
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("PHOENIX_TRACING", "false")
    monkeypatch.setattr(policy, "index_rules", lambda *args, **kwargs: None)
    monkeypatch.setattr(graph_module, "build_graph", lambda settings, *args:
                        build_graph(replace(settings, onemap=client, log=None), *args))
    st.cache_resource.clear()
    try:
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "streamlit_app.py"), default_timeout=20)
        app.run()
        assert not app.exception
        app.text_area(key="brief").set_value("4-room under 600k, commute to Harbour Office within 45 min")
        def click(label):
            next(b for b in app.button if b.label == label).click().run()
            assert not app.exception
        click("Run research")
        assert any(field.label == "Commute to" and field.value == "Harbour Office" for field in app.text_input)
        notes = [m.value for m in app.markdown if "2 possible addresses" in m.value]
        assert len(notes) == 1 and "Harbour Office" in notes[0] and "after confirming" in notes[0]
        assert any("Waiting for your address" in m.value for m in app.markdown)
        click("Run with these filters")
        assert not any("after confirming" in m.value for m in app.markdown)
        assert any("Waiting for your address" in m.value for m in app.markdown)
        boxes = [b for b in app.selectbox if b.label == "Which address do you mean?"]
        assert boxes and boxes[0].value is None and not calls
        assert "2 SAMPLE ROAD" in boxes[0].options[1]
        assert next(b for b in app.button if b.label == "Use this destination").disabled
        choice = app.session_state["gate"]["candidates"][1]["id"]
        boxes[0].select(choice).run()
        click("Use this destination")
        assert calls == [(1.32, 103.82)]
        assert "2 sample road" in app.session_state["result"]["canonical_report"].lower()
    finally:
        st.cache_resource.clear()


def test_offline_walkthrough_shows_selected_address_and_minutes():
    from pathlib import Path
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    demo = Path(__file__).resolve().parents[1] / "scripts" / "demo_destination.py"
    assert demo.is_file(), "The offline hands-on demo should be runnable without any API keys"
    app = AppTest.from_file(str(demo)).run()
    assert not app.exception
    box = app.selectbox[0]
    assert box.value is None
    second = app.session_state["pending_gate"]["candidates"][1]["id"]
    box.select(second).run()
    next(b for b in app.button if b.label == "Use this destination").click().run()
    assert not app.exception
    assert "2 SAMPLE ROAD" in app.success[0].value
    assert "37" in app.success[0].value
    next(b for b in app.button if b.label == "Try the other address").click().run()
    assert app.selectbox[0].value is None
    app.selectbox[0].select(app.session_state["pending_gate"]["candidates"][0]["id"]).run()
    next(b for b in app.button if b.label == "Use this destination").click().run()
    assert "1 SAMPLE ROAD" in app.success[0].value and "14" in app.success[0].value
