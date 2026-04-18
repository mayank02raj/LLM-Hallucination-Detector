FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml .
COPY hallucination_detector/ hallucination_detector/

RUN pip install --no-cache-dir -e ".[all]" && \
    python -m spacy download en_core_web_sm

ENTRYPOINT ["python", "-m", "hallucination_detector"]
CMD ["--help"]
