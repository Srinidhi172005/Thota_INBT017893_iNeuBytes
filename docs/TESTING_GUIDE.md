# Testing Guide

## Backend Tests
```bash
pytest
```

Current tests validate:
- `/health`
- `/predict` success response
- `/predict` error handling for empty text

## Frontend Build Test
```bash
cd frontend
npm run build
```

## Manual API Test
```bash
curl -X POST http://localhost:5001/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"This prototype is useful."}'
```
