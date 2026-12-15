FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY data/templates ./data/templates
RUN pip install --no-cache-dir ".[dashboard,parquet]"

EXPOSE 8501
CMD ["streamlit", "run", "src/doppler_research/dashboard.py", "--server.address=0.0.0.0", "--server.port=8501"]
