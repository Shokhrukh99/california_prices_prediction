import streamlit as st
import pickle
import numpy as np

st.title('California Housing Prices')
st.write('Enter the house features to predict the median house value')

@st.cache_resource
def load_model():
    return pickle.load(open('model.pkl', 'rb'))

st.set_page_config(layout="wide", menu_items= {
        'Get Help': 'https://www.extremelycoolapp.com/help',
         'Report a bug': "https://www.extremelycoolapp.com/bug",
         'About': "# This is a header. This is an *extremely* cool app!"}
)


model = load_model()

col1, col2 = st.columns(2)
with col1:
    MedInc = st.number_input('Median Income (tens of thousands $)', 0.5, 15.0, 3.5)
    AveRooms = st.number_input("Average number of rooms", 1.0, 15.0, 5.5)
with col2:
    HouseAge = st.number_input("House age", 1, 50, 20)
    AveBedrms = st.number_input("Average number of bedrooms", 0, 5, 1)

Population = st.slider("Population", 200, 50000, 3000)
AveOccup = st.slider("Average occupancy", 1.0, 6.0, 3.0)


Latitude = st.slider("Latitude", 32.0, 42.0, 36.5)
Longitude = st.slider("Longitude", -125.0, -114.0, -120.5)

map = {'lat': [Latitude], 'lon': [Longitude]}
st.map(map, zoom=7)

features = np.array([[
    MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude
]])

if st.button("Predict"):    
    with st.spinner("Predicting..."):   
        pred = model.predict(features)[0]
    st.success(f"Estimated Median House Price: **${pred * 100000:,.2f}**")
