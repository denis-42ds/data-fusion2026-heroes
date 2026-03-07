FROM python:3.11-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ make curl \
    && rm -rf /var/lib/apt/lists/*

# Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY . .

# Ensure solutions dir exists
RUN mkdir -p solutions

# Default: run solver
CMD ["python", "src/solver.py", "--data", "data/", "--out", "solutions/submit.csv"]
