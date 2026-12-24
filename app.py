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

# 1. Initialize session state for the input box
if "review_text" not in st.session_state:
    st.session_state.review_text = ""

# 2. Helper function to update the text box when a button is clicked
def set_example(text):
    st.session_state.review_text = text

# 3. Preset example buttons in a neat 3-column row
st.write("Try an example:")
col1, col2, col3 = st.columns(3)

with col1:
    st.button(
        "Glowing review",
        on_click=set_example,
        args=("This movie was an absolute masterpiece. Incredible acting and a brilliant ending!",),
        use_container_width=True,
    )

with col2:
    st.button(
        "Harsh review",
        on_click=set_example,
        args=("Complete waste of time. The plot made no sense and the pacing was painfully slow.",),
        use_container_width=True,
    )

with col3:
    st.button(
        "Sarcastic / Tricky",
        on_click=set_example,
        args=("Oh great, another 2 hours of my life I'll never get back. Truly 'horribly good' cinema.",),
        use_container_width=True,
    )

# 4. Bind the text_area to the same key

review = st.text_area(
    "Enter a movie review:",
    key="review_text",
    placeholder="e.g., This movie was an absolute masterpiece!",
)
if st.button("Analyze Sentiment"):
    if review.strip():
        X = vectorizer.transform([review])
        probs = model.predict_proba(X)[0]
        neg_prob, pos_prob = float(probs[0]), float(probs[1])

        if pos_prob >= neg_prob:
            st.success(f"**Positive** ({pos_prob:.1%} confidence)")
        else:
            st.error(f"**Negative** ({neg_prob:.1%} confidence)")
            if pos_prob >= neg_prob:
            st.success(f"**Positive** ({pos_prob:.1%} confidence)")
        else:
            st.error(f"**Negative** ({neg_prob:.1%} confidence)")

        feature_names = vectorizer.get_feature_names_out()
        weights = model.coef_[0]
        row = X.toarray()[0]
        impacts = [(feature_names[i], row[i] * weights[i]) for i in row.nonzero()[0]]
        impacts.sort(key=lambda pair: pair[1], reverse=True)

        top_pos = [f"{w} (+{s:.2f})" for w, s in impacts[:3] if s > 0]
        top_neg = [f"{w} ({s:.2f})" for w, s in sorted(impacts, key=lambda pair: pair[1])[:3] if s < 0]

        st.caption(f"Top drivers — Positive: {', '.join(top_pos) or 'none'} | Negative: {', '.join(top_neg) or 'none'}")
    else:
        st.warning("Please enter a review first.")
    
