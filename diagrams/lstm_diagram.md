# LSTM Diagram

```mermaid
flowchart TD
  A[Cleaned Text] --> B[Keras Tokenizer]
  B --> C[Padded Sequences]
  C --> D[Embedding Layer]
  D --> E[LSTM Layer]
  E --> F[Dropout]
  F --> G[Dense Sigmoid Output]
  G --> H[Positive or Negative Sentiment]
  H --> I[Accuracy, Precision, Recall, F1]
```
