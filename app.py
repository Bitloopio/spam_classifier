import streamlit as st
import pickle

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("Spam Email Classifier")

message = st.text_area("Enter Message")

if st.button("Predict"):

    data = vectorizer.transform([message])

    prediction = model.predict(data)

    if prediction[0] == 1:
        st.error("Spam Message")
    else:
        st.success("Not Spam")