FROM python:3.12-slim

RUN useradd --system --uid 10001 lecar

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

ENV PYTHONUNBUFFERED=1 \
    LECAR_HOST=0.0.0.0 \
    LECAR_PORT=7001

USER lecar
EXPOSE 7001

# Asks the node for its stats the way any client would. "self" is only a label here.
HEALTHCHECK --interval=5s --timeout=4s --start-period=20s --retries=3 \
    CMD lecar stats --nodes "self=127.0.0.1:${LECAR_PORT}"

ENTRYPOINT ["lecar"]
CMD ["node"]
