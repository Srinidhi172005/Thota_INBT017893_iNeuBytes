# Architecture Diagram

```mermaid
flowchart LR
  User[Browser User] --> React[React + Vite Frontend]
  React --> Flask[Flask REST API]
  Flask --> Preprocess[Cleaning + Tokenization]
  Preprocess --> Model[Saved TF-IDF ML Pipeline]
  Model --> Response[Sentiment JSON + Recommendation]
  Response --> React
  Flask --> Artifacts[Reports, Metrics, Figures]
```
