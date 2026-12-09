FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY sample_docs ./sample_docs
RUN pip install --no-cache-dir --no-deps .

EXPOSE 8001
CMD ["uvicorn", "mini_rag.api:app", "--host", "0.0.0.0", "--port", "8001"]
