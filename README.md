# IMDb Sentiment Analysis Machine Learning Model

**[🚀 Try the Live Web Demo](https://imdb-sentiment-analysis-kyrmwy86yuj66ng2u3kxnw.streamlit.app)**

## Preview 
<img width="1408" height="782" alt="Screenshot 2026-12-08 at 4 37 56 PM" src="https://github.com/user-attachments/assets/fdf4bcc6-889c-46ea-882b-e83c2670eb39" />


An end-to-end Natural Language Processing (NLP) project that classifies movie reviews as positive or negative using a dataset of 50,000 IMDb reviews.

## 🚀 Tech Stack
* **Python**
* **Pandas** (Data handling)
* **Scikit-Learn** (TfidfVectorizer & LogisticRegression)
* **Joblib** (Model persistence)
* **Google Colab** (Training environment)

## 📊 How It Works
1. **Preprocessing & Vectorization:** Text reviews are transformed into numerical feature vectors using TF-IDF with unigrams and bigrams (`max_features=5000`).
2. **Model Training:** A Logistic Regression classifier is trained on an 80/20 train-test split of the 50,000-row dataset.
3. **Serialization:** The trained pipeline components are saved using `Joblib` (`sentiment_model.pkl` and `tfidf_vectorizer.pkl`) for rapid live inference without retraining.

## 💡 Key Learnings & Limitations
While the model achieves an accuracy of 89.87% on standard reviews, classical TF-IDF approaches can occasionally struggle with advanced linguistic nuance, sarcasm, or oxymorons (e.g., interpreting "horribly good" literally based on vocabulary weights). Future iterations could explore transformer-based models (like BERT) for deeper context comprehension.
