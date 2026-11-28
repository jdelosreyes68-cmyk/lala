import streamlit as st
from utils.reports import csv_bytes,xlsx_bytes

def render(df):
 st.title('Reports and Recommendations')
 st.subheader('Uploaded dataset summary')
 st.write(f'Records: {len(df):,} | Variables: {df.shape[1]}')
 st.dataframe(df.describe(include='all').transpose(),use_container_width=True)
 st.download_button('Download dataset as CSV',csv_bytes(df),'uploaded_data_export.csv','text/csv')
 st.download_button('Download dataset summary as Excel',xlsx_bytes(df.describe(include='all').transpose().reset_index()),'summary_report.xlsx','application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
 st.info('Recommendations should be interpreted in the context of your research and verified against the study framework and manuscript.')
