#!/bin/sh
set -eu

cd "$(dirname "$0")"
if [ -x .venv/bin/uvicorn ]; then
    uvicorn=.venv/bin/uvicorn
elif command -v uvicorn >/dev/null 2>&1; then
    uvicorn=uvicorn
else
    echo "Uvicorn is missing. Create .venv and install requirements.txt first." >&2
    exit 1
fi

exec "$uvicorn" app.main:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}"
