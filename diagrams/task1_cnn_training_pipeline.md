# Task 1 CNN Training Pipeline

```mermaid
flowchart TD
  A[Load CIFAR-10] --> B[Normalize Images]
  B --> C[Train / Validation / Test Split]
  C --> D[Traditional CNN Baseline]
  C --> E[Customized CNN]
  D --> F[Accuracy, Precision, Recall, F1]
  E --> F
  F --> G[Performance Comparison]
  F --> H[Confusion Matrices]
  F --> I[Training Curves]
```
