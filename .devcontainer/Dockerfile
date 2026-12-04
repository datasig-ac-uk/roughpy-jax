FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /workspaces/roughpy-jax

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gdb \
    git \
    openssh-client \
    && rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN uv venv ${VIRTUAL_ENV}

# Install the build backend and toolchain into the runtime environment so the
# editable roughpy-jax install can reuse the already-installed RoughPy package.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python ${VIRTUAL_ENV}/bin/python \
    "cmake>=3.30" \
    "hypothesis" \
    "jax" \
    "ninja>=1.11" \
    "pre-commit" \
    "pytest-benchmark" \
    "pytest" \
    "roughpy" \
    "ruff" \
    "scikit-build-core>=1.0" \
    "ty"

# Prevent accidental use of pip installed in python slim
RUN printf '#!/bin/sh\necho "Use uv pip" >&2\nexit 1\n' > /opt/venv/bin/pip && chmod +x /opt/venv/bin/pip
