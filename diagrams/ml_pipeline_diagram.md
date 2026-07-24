# ML Pipeline Diagram

```mermaid
flowchart TD
  A[Raw Reviews] --> B[Lowercase]
  B --> C[Remove Punctuation and Digits]
  C --> D[Remove Stopwords]
  D --> E[Tokenization]
  E --> F[TF-IDF Vectorization]
  F --> G[Logistic Regression]
  F --> H[Linear SVM]
  G --> I[Metrics + Confusion Matrix]
  H --> I
  I --> J[Performance Comparison]
```
