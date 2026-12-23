"""Minimal UI. It only calls the API."""
import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.title("Kubernetes docs Q&A")

with st.form("ask"):
    question = st.text_input("Your question", max_chars=500)
    submitted = st.form_submit_button("Ask")

if submitted:
    try:
        with st.spinner("Searching the docs..."):
            response = httpx.post(f"{API_URL}/ask", json={"question": question}, timeout=90)
        data = response.json()
    except (httpx.HTTPError, ValueError):
        st.error(f"Could not get a response from the API at {API_URL}.")
        st.stop()

    if response.status_code == 422:
        st.error("Please enter a question between 3 and 500 characters.")
    elif response.status_code != 200:
        st.error(data.get("error", {}).get("message", "The request failed."))
    else:
        if data["refused"]:
            st.warning(f"Refused ({data['refusal_reason']}): {data['answer']}")
            st.subheader("Closest sections searched")
        else:
            st.markdown(data["answer"])
            st.subheader("Sources")
        for source in data["sources"]:
            st.markdown(f"- [{source['page']}: {source['section']}]({source['url']})")
