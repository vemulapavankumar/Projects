import streamlit as st
import pickle

# Load model and vectorizer
model = pickle.load(open("logistic_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.set_page_config(page_title="Twitter Sentiment Analysis")

st.title("🐦 Twitter Sentiment Analysis")

st.write("Enter a tweet below to analyze its sentiment.")

tweet = st.text_area("Type your tweet here:")

if st.button("Predict"):
    if tweet.strip() != "":
        data = vectorizer.transform([tweet])
        result = model.predict(data)[0]

        if result == 0:
            st.error("Negative 😡")
        elif result == 1:
            st.warning("Neutral 😐")
        else:
            st.success("Positive 😊")
    else:
        st.warning("Please enter some text.")