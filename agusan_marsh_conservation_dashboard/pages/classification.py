import streamlit as st
from utils.models import classifier

def render(df):
 st.title('Predictive Classification')
 target=st.selectbox('Target variable',df.columns)
 features=st.multiselect('Predictor variables',[c for c in df.columns if c!=target],default=[c for c in df.columns if c!=target][:min(5,len(df.columns)-1)])
 model=st.selectbox('Classifier',['Decision Tree','Random Forest','Naive Bayes'])
 if st.button('Train and evaluate'):
  if not features: st.warning('Select predictor variables.'); return
  try:
   pipe,y,pred,acc,rep,cm=classifier(df,target,features,model)
   st.metric('Test accuracy',f'{acc:.3f}')
   st.subheader('Classification report'); st.dataframe(rep,use_container_width=True)
   st.subheader('Confusion matrix'); st.write(cm)
  except Exception as e: st.error(f'Model training failed: {e}')
