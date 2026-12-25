import streamlit as st
import pandas as pd
import joblib

from pathlib import Path

@st.cache_resource
def load_model():
    folder = Path(__file__).parent        # the folder holding this script
    return joblib.load(folder / "titanic_model.joblib")
model = load_model()

st.title("Titanic Survival Prediction")

pclass=st.selectbox("Passenger class",[1,2,3])
sex=st.selectbox("Sex",['male','female'])
titles=['Mr','Master','Rare'] if sex=='male' else ['Miss','Mrs','Rare']
title=st.selectbox('Title',titles)
age=st.number_input('Age',0.0,80.0,30.0)
fare = st.number_input('Ticket fare (British pounds, 1912)', 0.0, 520.0, 15.0)

ports = {'S': 'Southampton', 'C': 'Cherbourg', 'Q': 'Queenstown'}
embarked = st.selectbox('Port of boarding', ['S', 'C', 'Q'],
                        format_func=lambda code: ports[code])  # shows full names
sibsp=st.number_input('Siblings/spouses aboard',0,8,0)
parch=st.number_input('Parents/children aboard',0,6,0)

if st.button('Predict'):
  family_size=sibsp + parch + 1
  x=pd.DataFrame([{
      'Pclass':pclass,
      'Sex':{'male':0,'female':1}[sex],
      'Age':age,
      'Fare':fare,
      'Embarked':{'S':0,'C':1,'Q':2}[embarked],
      'FamilySize':family_size,
      'IsAlone':int(family_size==1),
      'Title':{'Mr':1,'Miss':2,'Mrs':3,'Master':4,'Rare':5}[title]}])
  chance=model.predict_proba(x)[0][1]
  st.write(f"Chance of survival: {chance:.1%}")
  if chance >= 0.5:                       # the cut-off
    st.success("Likely survived")         # green box
  else:
    st.error("Likely did not survive")    # red box
