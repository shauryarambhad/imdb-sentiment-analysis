import streamlit as st
import joblib

@st.cache_resource
def load_model():
    model = joblib.load("sentiment_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

model, vectorizer = load_model()

st.title("IMDb Movie Review Sentiment Analyzer")
st.write("Trained on 50,000 IMDb reviews using TF-IDF and Logistic Regression.")

review = st.text_area("Enter a movie review:", placeholder="e.g., This movie was an absolute masterpiece!")

if st.button("Analyze Sentiment"):
    if review.strip():
        X = vectorizer.transform([review])
        probs = model.predict_proba(X)[0]
        neg_prob, pos_prob = float(probs[0]), float(probs[1])

        if pos_prob >= neg_prob:
            st.success(f"**Positive** ({pos_prob:.1%} confidence)")
        else:
            st.error(f"**Negative** ({neg_prob:.1%} confidence)")
    else:
        st.warning("Please enter a review first.")
