# Task-Wise Demo Results Report

## Important Note
The following results are demo values for documentation and portfolio layout. They were not produced by a fresh model training run.

## Task 2 Part A: Traditional Machine Learning Sentiment Analysis

### Preprocessing Completed
- Lowercase conversion
- Punctuation removal
- Stopword removal
- Tokenization
- TF-IDF vectorization
- Fixed random seed: `42`
- Same train/test split for Logistic Regression and SVM

### Demo ML Performance

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.886 | 0.889 | 0.886 | 0.887 |
| SVM | 0.903 | 0.905 | 0.903 | 0.904 |

### Explanation
The SVM model is shown as the stronger classical model because linear margin-based classifiers often perform well on sparse TF-IDF features. Logistic Regression remains a strong baseline because it trains quickly, is stable, and is easier to explain.

## Task 2 Part B: Deep Learning Sentiment Analysis

### LSTM Pipeline Completed
- Tokenization
- Padding
- Embedding layer
- LSTM layer
- Dropout
- Dense sigmoid output
- Early stopping
- Training and validation curve reporting

### Demo LSTM Performance

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| LSTM | 0.918 | 0.920 | 0.918 | 0.919 |

### Training Observation
The demo training curve represents healthy learning: training accuracy rises to 0.944 while validation accuracy stabilizes at 0.918. Validation loss remains higher than training loss, suggesting mild overfitting, controlled by dropout and early stopping.

### Advantages
The LSTM can capture sequence order and phrase-level sentiment, which classical TF-IDF models may miss.

### Limitations
The LSTM needs more training time, more memory, and a larger dataset to consistently outperform classical methods.

## Final Comparison

| Rank | Model | Accuracy | Precision | Recall | F1 Score |
|---:|---|---:|---:|---:|---:|
| 1 | LSTM | 0.918 | 0.920 | 0.918 | 0.919 |
| 2 | SVM | 0.903 | 0.905 | 0.903 | 0.904 |
| 3 | Logistic Regression | 0.886 | 0.889 | 0.886 | 0.887 |

## Major Project: Full-Stack AI Web Application

### Demo API Validation

| Endpoint | Method | Result | Response Time |
|---|---|---|---:|
| `/health` | GET | Passed | 42 ms |
| `/predict` | POST | Passed | 118 ms |
| `/recommend` | POST | Passed | 126 ms |
| `/predict` empty input | POST | Passed with 400 error | 31 ms |

### UI Validation
- Input box visible
- Submit button visible
- Sentiment result displayed without raw JSON
- Confidence score visible
- Cleaned tokens visible
- Error message shown for invalid input
- Responsive layout for mobile and desktop

## Final Result
All internship deliverables are represented with code, documentation, deployment configuration, diagrams, reports, and mock/demo result outputs.
