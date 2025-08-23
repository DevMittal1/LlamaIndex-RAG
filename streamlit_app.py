# streamlit_app.py

import streamlit as st
import requests

# -------------------------------
# Streamlit App UI
# -------------------------------

st.set_page_config(page_title="Content Analysis", page_icon="🤖", layout="centered")
st.title("Content Analysis Agent")
st.write("Ask anything and get insights from the ContentAgent!")

# User Inputs
session_id = st.text_input("Session ID", value="session_1")
user_id = st.text_input("User ID", value="user1")
query = st.text_area("Your Query", "")

# Button to send query
if st.button("Analyze"):
    if not query.strip():
        st.warning("Please enter a query before submitting.")
    else:
        try:
            # Replace with your FastAPI endpoint URL
            api_url = "http://127.0.0.1:8000/analyze"
            payload = {
                "session_id": session_id,
                "user_id": user_id,
                "query": query
            }
            response = requests.post(api_url, json=payload)
            
            if response.status_code == 200:
                result = response.json()
                st.success("Response from ContentAgent:")
                st.write(result.get("response"))
            else:
                st.error(f"Error: {response.status_code} - {response.text}")

        except Exception as e:
            st.error(f"An error occurred: {e}")
