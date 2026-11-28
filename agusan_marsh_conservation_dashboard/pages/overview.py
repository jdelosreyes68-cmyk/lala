import streamlit as st
import pandas as pd

def render(df):
 st.title('Dashboard Overview')
 a,b,c,d=st.columns(4)
 a.metric('Respondent records',f'{len(df):,}')
 b.metric('Variables',f'{df.shape[1]:,}')
 c.metric('Missing cells',f'{int(df.isna().sum().sum()):,}')
 d.metric('Duplicate rows',f'{int(df.duplicated().sum()):,}')
 st.subheader('Dataset preview')
 st.dataframe(df.head(10),use_container_width=True)
 st.subheader('Data completeness')
 miss=df.isna().sum().rename('Missing values').to_frame(); miss['Percent']=100*miss['Missing values']/max(len(df),1)
 st.dataframe(miss,use_container_width=True)
 st.caption('These summaries are computed from the uploaded dataset. Manuscript benchmarks are not mixed into live results.')
