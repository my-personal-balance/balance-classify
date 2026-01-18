FROM python:3.13-slim

ARG src=src
ARG work_dir=/home/classify

ARG YOUR_ENV=production

WORKDIR ${work_dir}

COPY ${src}/              ${work_dir}/${src}
COPY pyproject.toml       ${work_dir}/
COPY README.md            ${work_dir}/

RUN apt-get update && apt-get install -y g++ libffi-dev
RUN pip install uv

# Project initialization:
RUN uv sync --no-dev

ENV PYTHONPATH=${work_dir}

CMD ["uv", "run", "uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
