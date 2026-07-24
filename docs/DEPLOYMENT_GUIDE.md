# Deployment Guide

## Render
Use `deployment/render.yaml`.

## Railway
Use `deployment/railway.json`.

## Docker
```bash
docker compose up --build
```

## Notes
The repository runs as a prototype. For production, add a WSGI server, secrets management, observability, and real model artifacts.
