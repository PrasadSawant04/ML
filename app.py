
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score


st.title("Gold Price Prediction")


df = pd.read_csv("gld_price_data.csv")

st.subheader("Dataset Preview")

if st.checkbox("Show Dataset"):
    st.write(df.head())


X = df[['SPX', 'USO', 'SLV', 'EUR/USD']]
y = df['GLD']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)

poly = PolynomialFeatures(degree=2)

X_train_poly = poly.fit_transform(X_train_scaled)
X_test_poly = poly.transform(X_test_scaled)

poly_model = LinearRegression()
poly_model.fit(X_train_poly, y_train)

rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

st.sidebar.header("Enter Input Values")

spx = st.sidebar.number_input("SPX", value=1400.0)
uso = st.sidebar.number_input("USO", value=35.0)
slv = st.sidebar.number_input("SLV", value=30.0)
eurusd = st.sidebar.number_input("EUR/USD", value=1.30)

model_choice = st.sidebar.selectbox("Select Model",["Linear Regression", "Polynomial Regression", "Random Forest"])


if st.sidebar.button("Predict"):

    input_data = np.array([[spx, uso, slv, eurusd]])

    if model_choice == "Linear Regression":
        input_scaled = scaler.transform(input_data)
        prediction = lr_model.predict(input_scaled)

    elif model_choice == "Polynomial Regression":
        input_scaled = scaler.transform(input_data)
        input_poly = poly.transform(input_scaled)
        prediction = poly_model.predict(input_poly)

    else:
        prediction = rf_model.predict(input_data)

    st.success(f"Predicted Gold Price: {prediction[0]:.2f}")


st.subheader("Model Accuracy Scores")

lr_pred = lr_model.predict(X_test_scaled)
poly_pred = poly_model.predict(X_test_poly)
rf_pred = rf_model.predict(X_test)

st.write("Linear Regression R2 Score:", r2_score(y_test, lr_pred))
st.write("Polynomial Regression R2 Score:", r2_score(y_test, poly_pred))
st.write("Random Forest R2 Score:", r2_score(y_test, rf_pred))


