# AAVAIL revenue-forecasting API
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Build the demo dataset and train the models so the container can serve
# predictions immediately. Replace data/cs-train with the real files and the
# image trains on them instead.
RUN python generate_data.py && python -c "import model; model.model_train()"

EXPOSE 8080
CMD ["gunicorn", "-b", "0.0.0.0:8080", "--timeout", "180", "app:app"]
