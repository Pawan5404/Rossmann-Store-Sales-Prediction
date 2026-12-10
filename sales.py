import streamlit as st
import joblib

modell=joblib.load('D:/Pawan/Machine Learning/Model 2/xgboost_model.pkl')

st.title('Rossmann Store Sales Prediction')
st.write('Prdeict daily store sales using XGBoost')

st.sidebar.header('Store Information')

store=st.sidebar.number_input('store ID',1,1115,1)
day=st.sidebar.selectbox('Day of week',[1,2,3,4,5,6,7])
prom=st.sidebar.selectbox('Promotion',[0,1])
school_holiday=st.sidebar.selectbox('School Holiday',[0,1])

st.sidebar.header('Data Information')

year=st.sidebar.selectbox('Year',[2013,2014,2015])
month=st.sidebar.selectbox('Month',list(range(1,12)))
date=st.sidebar.selectbox('Day',list(range(1,29)))

if st.button('Predict sales'):
    st.success('Prediction generated')
    st.write('Selected store: ',store)
    st.write('Selected date: ',f'{year}-{month}-{date}')
    st.write('Promotion: ',prom)
    st.write('School Holiday: ',school_holiday)
    