import streamlit as st
from utils.models import clustering

def render(df):
 st.title('K-Means Behavioral Clustering')
 cols=df.select_dtypes(include='number').columns.tolist()
 if len(cols)<2: st.warning('At least two numeric variables are needed.'); return
 selected=st.multiselect('Variables for clustering',cols,default=cols[:min(5,len(cols))])
 k=st.slider('Number of clusters',2,8,3)
 if len(selected)<2: st.warning('Select at least two variables.'); return
 if st.button('Run clustering'):
  labels,model,Z=clustering(df,selected,k); out=df.copy(); out['Cluster']=labels
  st.dataframe(out.groupby('Cluster')[selected].mean().round(3),use_container_width=True)
  st.bar_chart(out['Cluster'].value_counts().sort_index())
  st.download_button('Download cluster assignments',out.to_csv(index=False),'cluster_assignments.csv','text/csv')
