import streamlit as st
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import spearmanr

st.set_page_config(page_title='AMWS Conservation Analytics', page_icon='🌿', layout='wide')
st.title('🌿 Agusan Marsh Conservation Analytics')
st.caption('Community survey analytics for conservation planning | San Marcos, Bunawan, Agusan del Sur')

# -------------------- data and helpers --------------------
LIKERT = {'Strongly Disagree':1,'Disagree':2,'Neutral':3,'Agree':4,'Strongly Agree':5,
          'Never':1,'Rarely':2,'Sometimes':3,'Often':4,'Always':5,
          'Strongly':5,'Very Likely':5,'Likely':4,'Neutral / Unsure':3,'Unlikely':2,'Very Unlikely':1}

def clean_name(s):
    return str(s).replace('\n',' ').strip()

def get_data(upload):
    if upload is None: return None
    if upload.name.lower().endswith('.csv'): return pd.read_csv(upload)
    return pd.read_excel(upload)

def normalize_answer(v):
    if pd.isna(v): return np.nan
    s=str(v).strip()
    # common partial scale values found in the survey
    mapping={'Strongly':'Strongly Agree','Very Likely':'Very Likely','Likely':'Likely','Neutral':'Neutral',
             'Agree':'Agree','Disagree':'Disagree','Strongly Disagree':'Strongly Disagree',
             'Strongly Agree':'Strongly Agree','Always':'Always','Often':'Often','Sometimes':'Sometimes',
             'Rarely':'Rarely','Never':'Never','Very Unlikely':'Very Unlikely','Unlikely':'Unlikely'}
    return mapping.get(s,s)

def likert_num(s):
    return s.map(LIKERT)

def plot_bar(series, title, xlabel='', ylabel='Count'):
    fig,ax=plt.subplots(figsize=(8,4.2)); series.value_counts(dropna=False).plot(kind='bar',ax=ax)
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.tick_params(axis='x',rotation=30); fig.tight_layout(); st.pyplot(fig); plt.close(fig)

with st.sidebar:
    st.header('Navigation')
    page=st.radio('Go to',['Overview','Data Preparation','Demographic Profile','Knowledge & Attitudes','Behavioral Clusters','Participation Prediction','Correlations & Drivers','Community Feedback & CCP'],label_visibility='collapsed')
    st.divider()
    uploaded=st.file_uploader('Upload survey dataset', type=['xlsx','xls','csv'], help='Upload the survey response workbook or CSV. Results are generated only after upload.')

if uploaded is None:
    st.info('Upload your survey dataset in the left navigation to begin. No sample or fabricated results are displayed.')
    st.markdown('### Research objective alignment')
    st.markdown('''- **Objective 1:** profile survey responses and community demographics.\n- **Objective 2:** identify behavioral segments with K-Means.\n- **Objective 3:** classify future participation likelihood (Decision Tree, Naive Bayes, Random Forest).\n- **Objective 4:** examine relationships and model-based feature importance.\n- **Objective 5:** provide interactive analytics for conservation planning.\n- **Objective 6:** translate cluster profiles into suggested community conservation interventions.''')
    st.stop()

try: raw=get_data(uploaded)
except Exception as e:
    st.error(f'Could not read file: {e}'); st.stop()
raw.columns=[clean_name(c) for c in raw.columns]
consent_col=next((c for c in raw.columns if 'consent' in c.lower()),None)
if consent_col:
    raw=raw[raw[consent_col].astype(str).str.strip().str.lower().isin(['yes','true','1'])].copy()
df=raw.copy()
for c in df.select_dtypes(include='object').columns: df[c]=df[c].map(normalize_answer)

# Locate columns by question numbering (robust to long bilingual headers)
def qcol(n): return next((c for c in df.columns if str(c).startswith(f'{n}.') or f'[{n}.' in str(c) or f'[{n} ' in str(c)), None)
# explicit broad match on headers
cols={n:next((c for c in df.columns if str(c).startswith(f'{n}.') or f'[{n}.' in str(c) or f'[{n} ' in str(c)),None) for n in range(1,37)}
# q6-18 awareness/attitude; q19-25 behaviors; q26-30 willingness/intention; q31 target
q31=next((c for c in df.columns if '31.' in c and ('particip' in c.lower() or 'likelihood' in c.lower())),None)
q6_10=[c for c in df.columns if any(f'[{n}.' in c for n in range(6,11))]
q11_15=[c for c in df.columns if any(f'[{n}.' in c for n in range(11,16))]
q16_18=[c for c in df.columns if any(f'[{n}.' in c for n in range(16,19))]
q19_25=[c for c in df.columns if any(f'[{n}.' in c for n in range(19,26))]
q26_30=[c for c in df.columns if any(f'[{n}.' in c for n in range(26,31))]
# deduplicate, use discovered columns only
likert_cols=q6_10+q11_15+q16_18+q19_25+q26_30
num_df=pd.DataFrame(index=df.index)
for c in likert_cols: num_df[c]=likert_num(df[c])
# reverse-score negative attitude items 16-18 when numeric values map to scale (Likert agreement scale)
neg_cols=[c for c in q16_18 if c in num_df]
for c in neg_cols: num_df[c]=6-num_df[c]

# demographics by common header fragments
dem_cols=[c for c in df.columns if any(term in c.lower() for term in ['age','edad','gender','sekso','education','edukasyon','occupation','trabaho','distansya','distance'])]
# target recoding from Q31

def target_class(v):
    if pd.isna(v): return np.nan
    s=str(v).lower()
    if 'very likely' in s or s.strip()=='5': return 'Likely to participate'
    if s.strip()=='likely' or 'likely' in s and 'unlikely' not in s: return 'Likely to participate'
    if 'very unlikely' in s or 'unlikely' in s or 'not likely' in s: return 'Unlikely / uncertain'
    if 'neutral' in s or 'unsure' in s: return 'Unlikely / uncertain'
    return np.nan

if q31:
    df['_Participation Target']=df[q31].map(target_class)

# Data quality summary
missing=df.isna().sum(); dup=df.duplicated().sum()

if page=='Overview':
    st.subheader('Survey Overview')
    a,b,c,d=st.columns(4); a.metric('Survey records',len(df)); b.metric('Columns',df.shape[1]); c.metric('Duplicate rows',int(dup)); d.metric('Missing cells',int(df.isna().sum().sum()))
    st.markdown('#### Objective-aligned indicators')
    st.info('This overview summarizes uploaded survey records only. Clustering and predictive outputs are calculated in their dedicated sections.')
    if q31: st.metric('Participation target responses available',int(df['_Participation Target'].notna().sum()))
    st.dataframe(df.head(10),use_container_width=True)
    st.download_button('Download uploaded data as CSV',df.to_csv(index=False).encode('utf-8'), 'amws_uploaded_data.csv','text/csv')

elif page=='Data Preparation':
    st.subheader('Data Preparation & Quality')
    st.caption('Inspect missing values, duplicates, recognized response scales, and cleaned numeric survey scores.')
    st.metric('Duplicate rows',int(dup)); st.metric('Missing cells',int(df.isna().sum().sum()))
    quality=pd.DataFrame({'Column':df.columns,'Missing':df.isna().sum().values,'Missing %':(df.isna().mean()*100).round(1).values,'Data type':df.dtypes.astype(str).values})
    st.dataframe(quality,use_container_width=True)
    st.markdown('**Numeric conversion of recognized survey scales**')
    st.write('Scale values recognized include agreement, frequency, and participation likelihood. Negative attitude items (questions 16–18) are reverse-scored for composite behavioral analysis when recognized.')
    st.dataframe(num_df.head(12),use_container_width=True)
    st.download_button('Download numeric survey scores',num_df.to_csv(index=False).encode(),'amws_numeric_scores.csv','text/csv')

elif page=='Demographic Profile':
    st.subheader('Community Demographic Profile')
    if not dem_cols: st.warning('No demographic columns were automatically identified. Check the survey headers.')
    for c in dem_cols:
        with st.expander(c,expanded=False):
            plot_bar(df[c].fillna('Missing'),c)
    if dem_cols:
        st.dataframe(df[dem_cols].describe(include='all').T,use_container_width=True)

elif page=='Knowledge & Attitudes':
    st.subheader('Conservation Knowledge, Attitudes & Behavior')
    for group,title in [(q6_10,'Knowledge and awareness (Questions 6–10)'),(q11_15,'Positive conservation attitudes (Questions 11–15)'),(q16_18,'Perceived impact / negative statements (Questions 16–18)'),(q19_25,'Reported ecological behavior (Questions 19–25)'),(q26_30,'Willingness to engage (Questions 26–30')]:
        st.markdown('#### '+title)
        if group:
            scores=num_df[group].mean().sort_values(ascending=False)
            st.bar_chart(scores); st.dataframe(pd.DataFrame({'Mean score':scores.round(2),'Valid responses':num_df[group].count()}),use_container_width=True)
        else: st.caption('Question group not detected in this workbook.')

elif page=='Behavioral Clusters':
    st.subheader('K-Means Behavioral Segmentation')
    available=num_df.columns[num_df.notna().sum()>0].tolist()
    if len(available)<2: st.warning('At least two usable scored survey items are needed for clustering.')
    else:
        selected=st.multiselect('Select behavior/attitude items for clustering',available,default=available)
        k=st.slider('Number of clusters (K)',2,8,3)
        if selected:
            X=num_df[selected].copy().dropna()
            if len(X)<k: st.warning('Not enough complete rows for selected K.')
            else:
                scaler=StandardScaler(); xs=scaler.fit_transform(X)
                km=KMeans(n_clusters=k,random_state=42,n_init=10); labels=km.fit_predict(xs)
                out=df.loc[X.index].copy(); out['Cluster']=labels
                st.metric('Rows used',len(X)); st.metric('Rows omitted due to missing selected scores',len(df)-len(X))
                counts=out['Cluster'].value_counts().sort_index(); st.bar_chart(counts)
                profile=out.groupby('Cluster')[selected].mean(numeric_only=True).round(2)
                st.markdown('#### Cluster mean profiles (original 1–5 scale)'); st.dataframe(profile,use_container_width=True)
                st.markdown('#### Cluster size and composition'); st.dataframe(counts.rename('Members').to_frame(),use_container_width=True)
                st.download_button('Download cluster assignments',out.to_csv(index=False).encode(),'amws_cluster_assignments.csv','text/csv')
                st.caption('Clusters are algorithmic segments; interpret them using the profile table rather than assigning labels automatically.')

elif page=='Participation Prediction':
    st.subheader('Future Conservation Participation Classification')
    if not q31: st.warning('Question 31 target column was not detected. Confirm the header contains the Q31 participation likelihood item.')
    else:
        model_df=df[df['_Participation Target'].notna()].copy()
        st.metric('Records with target labels',len(model_df))
        st.write('Target labels are grouped as **Likely to participate** and **Unlikely / uncertain** based on Q31 response wording.')
        feature_candidates=[c for c in dem_cols+likert_cols if c in model_df.columns and c!=q31]
        # Avoid direct leakage from future participation target and willingness Q26-30 by default
        default_features=[c for c in feature_candidates if c not in q26_30]
        features=st.multiselect('Predictor variables (exclude Q31 and preferably Q26–30 to reduce target leakage)',feature_candidates,default=default_features)
        test_size=st.slider('Test set fraction',0.15,0.40,0.25,0.05)
        if len(model_df)<20: st.warning('Small sample size: model metrics may be unstable.')
        if features and model_df['_Participation Target'].nunique()>1:
            X=model_df[features]; y=model_df['_Participation Target']
            strat=y if y.value_counts().min()>=2 else None
            try: Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test_size,random_state=42,stratify=strat)
            except ValueError: Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test_size,random_state=42)
            cat=list(X.select_dtypes(include=['object','category']).columns); num=list(X.select_dtypes(exclude=['object','category']).columns)
            prep=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median'))]),num),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('ohe',OneHotEncoder(handle_unknown='ignore'))]),cat)])
            models={'Decision Tree':DecisionTreeClassifier(random_state=42,max_depth=5),'Naive Bayes':GaussianNB(),'Random Forest':RandomForestClassifier(n_estimators=300,random_state=42,class_weight='balanced')}
            results=[]; fitted={}
            for name,model in models.items():
                pipe=Pipeline([('prep',prep),('model',model)])
                try:
                    pipe.fit(Xtr,ytr); pred=pipe.predict(Xte); fitted[name]=pipe
                    results.append({'Model':name,'Accuracy':accuracy_score(yte,pred),'Precision (weighted)':precision_score(yte,pred,average='weighted',zero_division=0),'Recall (weighted)':recall_score(yte,pred,average='weighted',zero_division=0),'F1 (weighted)':f1_score(yte,pred,average='weighted',zero_division=0)})
                except Exception as e: st.error(f'{name} failed: {e}')
            if results:
                res=pd.DataFrame(results).set_index('Model'); st.dataframe(res.round(3),use_container_width=True); st.bar_chart(res[['Accuracy','F1 (weighted)']])
                chosen=st.selectbox('Inspect model',list(fitted.keys()),index=list(fitted.keys()).index('Random Forest') if 'Random Forest' in fitted else 0)
                pred=fitted[chosen].predict(Xte); labels=sorted(y.unique())
                cm=confusion_matrix(yte,pred,labels=labels)
                fig,ax=plt.subplots(figsize=(5,4)); sns.heatmap(cm,annot=True,fmt='d',xticklabels=labels,yticklabels=labels,ax=ax); ax.set_xlabel('Predicted'); ax.set_ylabel('Actual'); ax.set_title(chosen+' confusion matrix'); st.pyplot(fig); plt.close(fig)
                st.text(classification_report(yte,pred,zero_division=0))
                st.caption('Metrics are test-set estimates, not guarantees of future community participation. Report the split method and sample size in the manuscript.')
        else: st.info('Select predictor features and ensure the target contains both classes.')

elif page=='Correlations & Drivers':
    st.subheader('Spearman Associations & Random Forest Feature Importance')
    cols=[c for c in num_df.columns if num_df[c].notna().sum()>2]
    if len(cols)>=2:
        corr=num_df[cols].corr(method='spearman'); st.markdown('#### Spearman correlation matrix'); st.dataframe(corr.round(2),use_container_width=True)
        fig,ax=plt.subplots(figsize=(10,7)); sns.heatmap(corr,annot=True,cmap='coolwarm',center=0,ax=ax); st.pyplot(fig); plt.close(fig)
    if q31 and df['_Participation Target'].notna().sum()>10:
        st.markdown('#### Random Forest feature importance (predicting Q31)')
        target=df['_Participation Target']; idx=target.dropna().index
        candidates=[c for c in dem_cols+likert_cols if c in df.columns and c not in q26_30 and c!=q31]
        selected=st.multiselect('Choose variables for importance model',candidates,default=candidates)
        if selected and target.loc[idx].nunique()>1:
            X=df.loc[idx,selected]; y=target.loc[idx]
            cat=list(X.select_dtypes(include=['object','category']).columns); num=list(X.select_dtypes(exclude=['object','category']).columns)
            prep=ColumnTransformer([('num',SimpleImputer(strategy='median'),num),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('ohe',OneHotEncoder(handle_unknown='ignore'))]),cat)])
            pipe=Pipeline([('prep',prep),('rf',RandomForestClassifier(n_estimators=300,random_state=42,class_weight='balanced'))])
            try:
                pipe.fit(X,y); names=pipe.named_steps['prep'].get_feature_names_out(); imp=pipe.named_steps['rf'].feature_importances_
                importance=pd.Series(imp,index=names).sort_values(ascending=False).head(20); st.bar_chart(importance); st.dataframe(importance.rename('Importance').to_frame(),use_container_width=True)
            except Exception as e: st.warning(f'Feature importance could not be calculated: {e}')
    else: st.info('Q31 target is required for target-related feature importance.')

elif page=='Community Feedback & CCP':
    st.subheader('Open-ended Community Feedback & Cluster-informed Conservation Program')
    textcols=[c for c in df.columns if any(t in c.lower() for t in ['ideas or suggestions','problems observed','why do others not participate'])]
    if textcols:
        for c in textcols:
            st.markdown('#### '+c); vals=df[c].dropna().astype(str); st.metric('Responses',len(vals)); st.dataframe(vals.value_counts().head(30).rename('Frequency').to_frame(),use_container_width=True)
            st.download_button('Download responses: '+c,vals.to_csv(index=False).encode(), 'feedback_'+str(textcols.index(c)+1)+'.csv','text/csv')
    else: st.info('Open-ended response columns were not detected.')
    st.markdown('#### Cluster-specific Community Conservation Program (CCP) planning')
    st.write('Use the cluster profiles above to match interventions to demonstrated barriers and strengths. The suggestions below are a planning framework—not automatically inferred findings.')
    st.markdown('''| Profile evidence from cluster analysis | Possible CCP response |\n|---|---|\n| High awareness, low participation | Accessible schedules, transport support, invitations and local volunteer coordination |\n| Lower knowledge / awareness | Barangay-level information sessions, marsh education and locally understandable materials |\n| Positive attitudes, limited reported practices | Practical demonstrations, clean-up or habitat-care activities, tools and follow-up |\n| Strong participation and advocacy | Peer leadership, community monitoring roles and recognition |\n| Livelihood or access barriers expressed in feedback | Consult affected residents; co-design realistic activities and avoid punitive assumptions |''')
    st.caption('Confirm intervention assignments against actual cluster averages and open-ended feedback before presenting them as study conclusions.')

st.sidebar.caption('Analytics are calculated from the uploaded file in this session. Exported outputs are derived from the uploaded survey responses.')
