# Postman Testing Documentation

Base URL: `http://localhost:5000`

| Endpoint | Method | Input | Expected Response |
|---|---|---|---|
| `/health` | GET | None | `{"status":"ok","model_loaded":true}` |
| `/predict` | POST | `{"text":"The app is useful"}` | Sentiment JSON with cleaned text, label, confidence, and model |
| `/recommend` | POST | `{"text":"The product crashed"}` | Sentiment JSON plus recommendation |
| `/predict` error | POST | `{"text":""}` | HTTP 400 with friendly error message |

Each endpoint is documented in `postman/Sentiment_Analysis_API.postman_collection.json`.
