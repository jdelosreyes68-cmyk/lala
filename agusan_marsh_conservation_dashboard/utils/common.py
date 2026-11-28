import streamlit as st

def guard():
    if st.session_state.get('dataset') is None:
        st.info('Upload a survey dataset in the sidebar above the navigation to unlock dashboard analyses.')
        st.stop()

def title(sub):
    st.title(sub)
