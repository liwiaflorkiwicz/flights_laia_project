#!/bin/bash
set -e

echo "1. Pulling historical dataset via DVC from VM1"
dvc config core.no_scm true
if ! dvc pull data/processed/flights_2022_2023.parquet --force; then
  echo "WARNING: DVC pull failed; continuing with local cache / live logs."
fi

echo "2. Running Continuous Training pipeline"
exec python -m src.modeling.continuous_train "$@"
