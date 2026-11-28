# Evaluation-only image: Ragas and its model connectors on top of the application image.
# It is not part of docker-compose and nothing in the app uses it, so the production images stay unchanged.
#
#   docker build -f backend/Dockerfile -t ai-voice-calling-backend .
#   docker build -f evals/Dockerfile -t ai-voice-calling-evals .
#
ARG BASE=ai-voice-calling-backend
FROM ${BASE}

WORKDIR /app
COPY evals/requirements.txt evals/requirements.txt
RUN pip install --default-timeout=120 --retries 10 -r evals/requirements.txt
