import streamlit as st

def render(df):
 st.title('Demographic and Conservation Assessment')
 col=st.selectbox('Select variable to summarize',df.columns)
 st.subheader(f'Distribution: {col}')
 if df[col].dtype=='object' or df[col].nunique()<20:
  counts=df[col].fillna('Missing').astype(str).value_counts().rename_axis('Category').reset_index(name='Count')
  st.dataframe(counts,use_container_width=True); st.bar_chart(counts.set_index('Category'))
 else:
  st.write(df[col].describe()); st.histogram if False else None
