from pathlib import Path
import streamlit as st
from utils.data import load_upload,clean_data
from utils import common
from pages import overview,demographic,clustering,classification,statistics,conservation,reports

st.set_page_config(page_title='Agusan Marsh Conservation Dashboard',page_icon=None,layout='wide')
st.markdown(Path(__file__).parent.joinpath('assets/style.css').read_text(),unsafe_allow_html=True)
st.session_state.setdefault('dataset',None)
st.session_state.setdefault('raw_dataset',None)
with st.sidebar:
    st.title('Agusan Marsh Conservation')
    st.subheader('Upload Survey Dataset')
    upload=st.file_uploader('Upload CSV or Excel',type=['csv','xlsx','xls'],label_visibility='collapsed')
    if upload is not None:
        try:
            df=load_upload(upload)
            st.session_state.raw_dataset=df
            st.session_state.dataset=clean_data(df)
            st.success(f'Dataset loaded: {len(df):,} rows')
        except Exception as e: st.error(f'Unable to read file: {e}')
    elif st.session_state.dataset is not None:
        st.caption('Dataset currently loaded')
    st.divider()
    nav=st.radio('Navigation',['Dashboard Overview','Demographic and Conservation Assessment','K-Means Behavioral Clustering','Predictive Classification','Statistical and Feature Analysis','Conservation Analytics','Reports and Recommendations'],label_visibility='collapsed')

if st.session_state.dataset is None:
    st.title('Dashboard Overview')
    st.info('No dataset uploaded. Upload your survey dataset using the sidebar to begin. No analytical outputs are displayed until data is uploaded.')
    st.caption('The dashboard uses uploaded data only. Manuscript-reported results are not preloaded as live dashboard outputs.')
    st.stop()

pages={'Dashboard Overview':overview,'Demographic and Conservation Assessment':demographic,'K-Means Behavioral Clustering':clustering,'Predictive Classification':classification,'Statistical and Feature Analysis':statistics,'Conservation Analytics':conservation,'Reports and Recommendations':reports}
pages[nav].render(st.session_state.dataset)
