# Major Project API Documentation

Artifact type: **Prototype / Mock**.

## `GET /health`
Returns API status and model loading status.

## `POST /predict`
Request:

```json
{ "text": "The prototype is useful." }
```

Response:

```json
{
  "sentiment": "positive",
  "label": 1,
  "confidence": 0.86
}
```

## `POST /recommend`
Returns sentiment plus a mock recommendation.
