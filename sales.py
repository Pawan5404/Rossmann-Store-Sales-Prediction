import os
from datetime import date

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Rossmann Store Sales Prediction', layout='centered')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'xgboost_model.pkl')
STORE_PATH = os.path.join(BASE_DIR, 'store.csv')

# Exact 19 features, in the exact order the model was trained on (see Model.ipynb)
FEATURES = [
    'Store', 'DayOfWeek', 'Open', 'Promo', 'StateHoliday', 'SchoolHoliday',
    'StoreType', 'Assortment', 'CompetitionDistance',
    'CompetitionOpenSinceMonth', 'CompetitionOpenSinceYear',
    'Promo2', 'Promo2SinceWeek', 'Promo2SinceYear', 'PromoInterval',
    'Year', 'Month', 'Day', 'Week',
]

# OrdinalEncoder in the notebook sorts categories alphabetically (as strings),
# so these are the codes it produced.
STATE_HOLIDAY_CODES = {'None': 0, 'Public holiday (a)': 1, 'Easter (b)': 2, 'Christmas (c)': 3}
STORE_TYPE_CODES = {'a': 0, 'b': 1, 'c': 2, 'd': 3}
ASSORTMENT_CODES = {'a': 0, 'b': 1, 'c': 2}
PROMO_INTERVAL_CODES = {
    'Feb,May,Aug,Nov': 0,
    'Jan,Apr,Jul,Oct': 1,
    'Mar,Jun,Sept,Dec': 2,
    'No Promo': 3,
}

TRAIN_START = date(2013, 1, 1)
TRAIN_END = date(2015, 7, 31)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_stores():
    """Load store.csv (same cleaning as the notebook). Returns None if the file is missing."""
    if not os.path.exists(STORE_PATH):
        return None
    stores = pd.read_csv(STORE_PATH)
    stores['CompetitionDistance'] = stores['CompetitionDistance'].fillna(
        stores['CompetitionDistance'].median()
    )
    for col in ['CompetitionOpenSinceMonth', 'CompetitionOpenSinceYear',
                'Promo2SinceYear', 'Promo2SinceWeek']:
        stores[col] = stores[col].fillna(0)
    stores['PromoInterval'] = stores['PromoInterval'].fillna('No Promo')
    return stores.set_index('Store')


model = load_model()
stores = load_stores()

st.title('Rossmann Store Sales Prediction')
st.write('Predict daily store sales using XGBoost')

# ---------------------------------------------------------------- sidebar
st.sidebar.header('Store Information')
store_id = st.sidebar.number_input('Store ID', min_value=1, max_value=1115, value=1, step=1)

if stores is not None:
    row = stores.loc[int(store_id)]
    store_type = str(row['StoreType'])
    assortment = str(row['Assortment'])
    comp_distance = float(row['CompetitionDistance'])
    comp_month = int(row['CompetitionOpenSinceMonth'])
    comp_year = int(row['CompetitionOpenSinceYear'])
    promo2 = int(row['Promo2'])
    promo2_week = int(row['Promo2SinceWeek'])
    promo2_year = int(row['Promo2SinceYear'])
    promo_interval = str(row['PromoInterval'])
    st.sidebar.caption(
        f'Store {int(store_id)}: type {store_type}, assortment {assortment}, '
        f'competitor {comp_distance:,.0f} m away, Promo2 {"on" if promo2 else "off"}'
    )
else:
    st.sidebar.info('store.csv not found next to sales.py, so enter the store details manually.')
    store_type = st.sidebar.selectbox('Store type', list(STORE_TYPE_CODES))
    assortment = st.sidebar.selectbox('Assortment', list(ASSORTMENT_CODES))
    comp_distance = st.sidebar.number_input('Competition distance (m)', min_value=0.0, value=2330.0)
    comp_month = st.sidebar.number_input('Competition open since month (0 = none)', 0, 12, 0)
    comp_year = st.sidebar.number_input('Competition open since year (0 = none)', 0, 2015, 0)
    promo2 = int(st.sidebar.checkbox('Participating in Promo2'))
    promo2_week = st.sidebar.number_input('Promo2 since week (0 = none)', 0, 53, 0)
    promo2_year = st.sidebar.number_input('Promo2 since year (0 = none)', 0, 2015, 0)
    promo_interval = st.sidebar.selectbox('Promo interval', list(PROMO_INTERVAL_CODES), index=3)

st.sidebar.header('Day Information')
selected_date = st.sidebar.date_input(
    'Date', value=date(2015, 6, 15), min_value=date(2013, 1, 1), max_value=date(2016, 12, 31)
)
promo = st.sidebar.selectbox('Promotion today', [0, 1], format_func=lambda v: 'Yes' if v else 'No')
school_holiday = st.sidebar.selectbox('School holiday', [0, 1], format_func=lambda v: 'Yes' if v else 'No')
state_holiday = st.sidebar.selectbox('State holiday', list(STATE_HOLIDAY_CODES))

# ---------------------------------------------------------------- predict
if st.button('Predict sales'):
    input_data = pd.DataFrame({
        'Store': [int(store_id)],
        'DayOfWeek': [selected_date.isoweekday()],          # 1 = Monday ... 7 = Sunday
        'Open': [1],                                         # model was trained on open days only
        'Promo': [int(promo)],
        'StateHoliday': [STATE_HOLIDAY_CODES[state_holiday]],
        'SchoolHoliday': [int(school_holiday)],
        'StoreType': [STORE_TYPE_CODES[store_type]],
        'Assortment': [ASSORTMENT_CODES[assortment]],
        'CompetitionDistance': [float(comp_distance)],
        'CompetitionOpenSinceMonth': [float(comp_month)],
        'CompetitionOpenSinceYear': [float(comp_year)],
        'Promo2': [int(promo2)],
        'Promo2SinceWeek': [float(promo2_week)],
        'Promo2SinceYear': [float(promo2_year)],
        'PromoInterval': [PROMO_INTERVAL_CODES[promo_interval]],
        'Year': [selected_date.year],
        'Month': [selected_date.month],
        'Day': [selected_date.day],
        'Week': [int(selected_date.isocalendar()[1])],       # ISO week, same as the notebook
    })

    # Guarantee column order/names match what the model was fitted with
    expected_cols = list(getattr(model, 'feature_names_in_', FEATURES))
    input_data = input_data[expected_cols]

    prediction = float(model.predict(input_data)[0])

    st.subheader('Predicted Sales')
    st.success(f'Predicted Daily Sales: {prediction:,.2f}')

    if not (TRAIN_START <= selected_date <= TRAIN_END):
        st.warning(
            'This date is outside the model\'s training period '
            '(2013-01-01 to 2015-07-31), so treat the prediction with extra caution.'
        )

    with st.expander('Show model input'):
        st.dataframe(input_data)