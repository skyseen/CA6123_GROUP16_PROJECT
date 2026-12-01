"""Run from the repository root: python -m streamlit run scripts/demo_destination.py"""
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from hdb_advisor.destination_ui import destination_picker
from hdb_advisor.graph import Settings, build_graph, prepare_turn
from hdb_advisor.market import ingest_csv, singapore_today


class DemoMap:
    """Synthetic OneMap responses for this demonstration only."""
    def search(self, query, **_):
        if query.startswith("10 SAMPLE"):
            return [{"BLK_NO": "10", "ROAD_NAME": "SAMPLE ROAD", "ADDRESS": "10 SAMPLE ROAD",
                     "POSTAL": "123456", "LATITUDE": 1.34, "LONGITUDE": 103.80}]
        return [{"SEARCHVAL": "HARBOUR OFFICE", "ADDRESS": addr, "LATITUDE": lat, "LONGITUDE": lon}
                for addr, lat, lon in [("1 SAMPLE ROAD", 1.30, 103.80), ("2 SAMPLE ROAD", 1.32, 103.82)]]

    def transit(self, start, end, day):
        return {(1.30, 103.80): 14 * 60, (1.32, 103.82): 37 * 60}[end]


st.title("Which Harbour Office?")
st.caption("Offline demo · synthetic addresses, sale and travel times · no API keys or network calls")
st.write("Approved search: a 4-room flat under S$600,000, within 45 minutes of Harbour Office.")
cfg = {"configurable": {"thread_id": "demo/buyer"}}
if "demo_graph" not in st.session_state:
    temp = TemporaryDirectory(prefix="hdb-commute-demo-")
    folder = Path(temp.name)
    seed = folder / "sales.csv"
    seed.write_text("month,town,flat_type,block,street_name,storey_range,floor_area_sqm,flat_model,"
                    "lease_commence_date,remaining_lease,resale_price\n"
                    f"{singapore_today():%Y-%m},TAMPINES,4 ROOM,10,SAMPLE RD,04 TO 06,92,MODEL A,1990,63 years,500000\n")
    db = folder / "demo.db"
    ingest_csv(db, seed)
    graph = build_graph(Settings(db, onemap=DemoMap()), InMemorySaver())
    graph.invoke(prepare_turn("4-room under 600k, commute to Harbour Office within 45 min"), cfg)
    result = graph.invoke(Command(resume={"action": "approve"}), cfg)
    st.session_state.update(demo_dir=temp, demo_graph=graph, pending_gate=result["__interrupt__"][0].value)

if st.session_state.pending_gate:
    decision = destination_picker(st.session_state.pending_gate)
    if decision:
        result = st.session_state.demo_graph.invoke(Command(resume=decision), cfg)
        st.session_state.update(pending_gate=None, demo_result=result)
        st.rerun()
else:
    result = st.session_state.demo_result
    if result["cancelled"]:
        st.info("Cancelled. No commute was calculated.")
    else:
        route = result["routes"][0]
        st.success(f"Selected {result['destination']['address']} · simulated commute: {route['duration_min']:g} min")
        st.caption(f"Route endpoint: {route['anchor_id']}")
        with st.expander("Show the report"):
            st.markdown(result["canonical_report"])
    if st.button("Try the other address"):
        for name in ("demo_graph", "demo_dir", "pending_gate", "demo_result"):
            st.session_state.pop(name, None)
        st.rerun()
