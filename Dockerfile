FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Build deps for some wheels (numpy etc on slim).
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt setup.py README.md ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY src ./src
COPY prompts ./prompts
COPY evals ./evals
COPY configs ./configs
RUN pip install -e .

# default: print help. Override the cmd to run something useful, e.g.
#   docker run --rm -e OPENAI_API_KEY=$OPENAI_API_KEY pet \
#       run prompts/classify_sentiment_v1.j2 evals/sentiment_small.jsonl
ENTRYPOINT ["pet"]
CMD ["--help"]
