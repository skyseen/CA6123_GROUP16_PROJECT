"""The same destination picker is used in the full app and the offline walkthrough."""
import streamlit as st


def destination_picker(gate):
    # No default. The browser returns an identifier, not trusted coordinates.
    st.subheader("Choose your commute destination")
    st.caption("Select the address you want to reach. No route is calculated until you confirm.")
    st.text(gate["query"])
    choices = {c["id"]: c for c in gate["candidates"]}

    def display(key):
        c = choices[key]
        where = c.get("address") or "Address not supplied"
        return f"{c['label']} — {where} ({c['lat']}, {c['lon']})"

    selected = st.selectbox("Which address do you mean?", list(choices), index=None,
                            format_func=display, placeholder="Choose an address")
    use, cancel = st.columns(2)
    if use.button("Use this destination", type="primary", disabled=selected is None):
        return {"action": "select", "id": selected}
    if cancel.button("Cancel this search"):
        return {"action": "cancel"}
    return None
