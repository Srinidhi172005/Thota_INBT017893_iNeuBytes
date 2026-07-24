# Troubleshooting

## Port 5000 or 5001 Already in Use
Change `API_PORT` in `.env` and update `VITE_API_URL`.

## TensorFlow Install Issues
TensorFlow may not install on every Python version. The repository keeps TensorFlow optional and includes demo output generators.

## Frontend Cannot Reach API
Confirm the backend is running and `VITE_API_URL` points to the correct port.

## Missing Model File
Run:
```bash
python src/train_models.py
```
