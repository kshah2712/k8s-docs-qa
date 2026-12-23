FROM python:3.12-slim
WORKDIR /srv
ENV FASTEMBED_CACHE_PATH=/srv/data/models
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000 8501
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
