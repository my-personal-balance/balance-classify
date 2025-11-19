FROM python:3.13-alpine

ARG src=src
ARG work_dir=/home/classify

ARG YOUR_ENV=production

WORKDIR ${work_dir}

COPY ${src}/              ${work_dir}/${src}
COPY uv.lock              ${work_dir}/
COPY pyproject.toml       ${work_dir}/
COPY README.md            ${work_dir}/

COPY transactions.index   ${work_dir}/
COPY transactions.pkl     ${work_dir}/

RUN apk add --no-cache g++ linux-headers libffi-dev
RUN pip install uv

# Project initialization:
RUN uv sync --no-dev --locked --group production

ENV PYTHONPATH=${work_dir}

CMD ["uv", "run", "uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
