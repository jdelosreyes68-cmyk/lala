import pandas as pd, numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

def clustering(df, cols, k=3):
    X=df[cols].apply(pd.to_numeric,errors='coerce')
    X=X.fillna(X.median()).fillna(0)
    Z=StandardScaler().fit_transform(X)
    model=KMeans(n_clusters=k,init='k-means++',random_state=42,n_init=10)
    return model.fit_predict(Z),model,Z

def classifier(df, target, features, model_name='Random Forest'):
    data=df[features+[target]].dropna(subset=[target]).copy()
    X=data[features]; y=data[target]
    if y.nunique()<2: raise ValueError('Target must have at least two classes.')
    num=X.select_dtypes(include='number').columns.tolist(); cat=[c for c in features if c not in num]
    prep=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median'))]),num),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),cat)])
    models={'Decision Tree':DecisionTreeClassifier(random_state=42),'Random Forest':RandomForestClassifier(n_estimators=200,random_state=42),'Naive Bayes':GaussianNB()}
    pipe=Pipeline([('prep',prep),('model',models[model_name])])
    strat=y if y.value_counts().min()>=2 else None
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=strat)
    pipe.fit(Xtr,ytr); pred=pipe.predict(Xte)
    return pipe, yte,pred,accuracy_score(yte,pred),classification_report(yte,pred,output_dict=True,zero_division=0),confusion_matrix(yte,pred)
