import streamlit as st
from scipy.stats import spearmanr
import pandas as pd

def render(df):
 st.title('Statistical and Feature Analysis')
 numeric=df.select_dtypes(include='number')
 if numeric.shape[1]<2: st.warning('At least two numeric columns are needed.'); return
 st.subheader('Descriptive statistics'); st.dataframe(numeric.describe().T,use_container_width=True)
 st.subheader('Spearman correlation')
 st.dataframe(numeric.corr(method='spearman'),use_container_width=True)
 col1,col2=st.columns(2)
 with col1: x=st.selectbox('Variable X',numeric.columns,key='sx')
 with col2: y=st.selectbox('Variable Y',numeric.columns,index=min(1,len(numeric.columns)-1),key='sy')
 if x!=y:
  r,p=spearmanr(numeric[x],numeric[y],nan_policy='omit'); st.metric('Spearman rho',f'{r:.3f}'); st.write('p-value:',p)
