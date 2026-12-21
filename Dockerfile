FROM starwitorg/base-python-image:3.13.1-py3.13-ptr2.1.5 AS build

ARG POETRY_VERSION
ENV POETRY_HOME=/opt/poetry
RUN curl -sSL https://install.python-poetry.org | python3 -
ENV PATH="${POETRY_HOME}/bin:${PATH}"

# Copy only files that are necessary to install dependencies
COPY poetry.lock poetry.toml pyproject.toml /code/

WORKDIR /code
# Install runtime dependencies only (no dev group, no pip in the venv) and strip files that are not needed at runtime
RUN POETRY_VIRTUALENVS_OPTIONS_NO_PIP=true poetry install --only main --no-root --no-interaction \
    && find .venv \( -name '__pycache__' -o -name 'tests' \) -type d -prune -exec rm -rf {} + \
    && find .venv -name '*.pyi' -delete


### Main artifact / deliverable image

FROM python:3.13-slim

RUN apt-get update \
    && apt-get install --no-install-recommends -y libturbojpeg0 \
    && rm -rf /var/lib/apt/lists/*

# Create a non-root user and group
RUN addgroup --system appgroup && adduser --system --ingroup appgroup appuser

WORKDIR /code
# Files stay owned by root (read-only for the app user); chown -R would duplicate all files in an extra layer
COPY --from=build /code/.venv /code/.venv
COPY main.py /code/
COPY video_source_py /code/video_source_py

# Switch to non-root user
USER appuser

ENV PATH="/code/.venv/bin:$PATH"
CMD [ "python", "main.py" ]
