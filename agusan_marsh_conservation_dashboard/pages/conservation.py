import streamlit as st

def render(df):
 st.title('Conservation Analytics')
 st.write('Explore uploaded survey variables related to conservation perceptions, behaviors, and participation.')
 col=st.selectbox('Variable',df.columns)
 if df[col].dtype=='object' or df[col].nunique()<30:
  st.dataframe(df[col].value_counts(dropna=False).rename('Frequency').to_frame(),use_container_width=True)
 else:
  st.write(df[col].describe()); st.line_chart(df[col].dropna().reset_index(drop=True))
