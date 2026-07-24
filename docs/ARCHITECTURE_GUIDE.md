# Architecture Guide

## Repository Architecture
```mermaid
flowchart TD
  A[Sample Data] --> B[Task 1 CNN Demo]
  A --> C[Task 2 Sentiment Demo]
  C --> D[Saved Sentiment Model]
  D --> E[Flask API Prototype]
  E --> F[React Frontend Prototype]
  B --> G[Reports and GitHub Images]
  C --> G
  F --> G
```

## Major Project Runtime
```mermaid
sequenceDiagram
  participant User
  participant React
  participant Flask
  participant Model
  User->>React: Enter review text
  React->>Flask: POST /predict
  Flask->>Model: Clean text and predict
  Model-->>Flask: Sentiment label
  Flask-->>React: JSON response
  React-->>User: Display result
```
