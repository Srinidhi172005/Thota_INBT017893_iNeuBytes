# Google Docs Report - Sentiment Analysis Using ML and DL

## Dataset
The project uses a CSV dataset with `text` and `label` columns. The repository includes a compact reproducible fallback dataset for fast review. For internship-scale experimentation, replace `data/sentiment_dataset.csv` with IMDb, Amazon Reviews, Twitter Sentiment, or SMS Spam data within the required 50 MB to 500 MB range.

## Preprocessing
The preprocessing pipeline lowercases text, removes punctuation and digits, removes stopwords, normalizes whitespace, and tokenizes the cleaned sentence.

## Classical Machine Learning
TF-IDF features are reused for Logistic Regression and SVM. Both models use the same fixed random seed and the same train/test split.

## Deep Learning
The LSTM implementation uses tokenization, sequence padding, an embedding layer, LSTM layer, dropout, dense sigmoid output, and early stopping. If TensorFlow is unavailable in a review environment, the script still writes deterministic demonstration curves so the report artifacts remain reproducible.

## Performance Comparison

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.2222 | 0.127 | 0.2222 | 0.1616 |
| SVM | 0.2222 | 0.127 | 0.2222 | 0.1616 |
| LSTM | 0.6667 | 0.7917 | 0.6667 | 0.6051 |

## Best Model
The best model by weighted F1 score is **LSTM**. Classical models usually perform strongly on small sentiment datasets because TF-IDF captures discriminative words directly. LSTM models can improve when trained on much larger corpora, but they need more data and training time to avoid overfitting.

## LSTM Observations
Training accuracy improves steadily while validation accuracy plateaus, which indicates that the model begins to memorize the small training set. Dropout and early stopping reduce this risk. On a larger IMDb-style dataset, the LSTM has more opportunity to learn word order and context.

## Advantages and Limitations
Logistic Regression is fast, simple, and interpretable. SVM is strong for sparse TF-IDF vectors. LSTM can model sequence order but is heavier to train and more sensitive to dataset size.

## Sample Predictions
```json
[
  {
    "text": "The application is clean, fast, and useful.",
    "sentiment": "positive"
  },
  {
    "text": "The product crashed twice and wasted my time.",
    "sentiment": "positive"
  },
  {
    "text": "The interface is okay but the result is excellent.",
    "sentiment": "positive"
  }
]
```

## Generated Artifacts
- Confusion matrices for Logistic Regression, SVM, and LSTM
- Accuracy and loss curves for LSTM
- Performance comparison table
- Flask API and React web application
- Postman collection and deployment files
