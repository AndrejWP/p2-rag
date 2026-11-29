#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/docker

docker compose --profile tools config --quiet
docker compose up -d --wait db
docker compose --profile tools build rag
docker compose ps | tee results/docker/compose-ps.txt
docker ps | tee results/docker/docker-ps.txt

docker compose run --rm -T rag ingest | tee results/docker/ingest.json
docker compose run --rm -T rag ingest | tee results/docker/repeat-ingest.json
docker compose run --rm -T rag inspect | tee results/docker/inspect.json
docker compose run --rm -T -e RAG_LLM_URL= rag evaluate > results/docker/retrieval.json

python3 - <<'PY'
import json
from pathlib import Path

path = Path("results/docker")
repeat = json.loads((path / "repeat-ingest.json").read_text())
db = json.loads((path / "inspect.json").read_text())
evaluation = json.loads((path / "retrieval.json").read_text())
assert repeat["loaded"] == 0 and repeat["unchanged"] == 7, repeat
assert db["counts"] == {"documents": 7, "chunks": 20, "staff_chunks": 18}, db
assert {"chunks_embedding_hnsw", "chunks_fts_gin"}.issubset(db["indexes"]), db
assert evaluation["answerable_cases"] == 13, evaluation["answerable_cases"]
assert evaluation["scope_checks"] == {"passed": 1, "total": 1}, evaluation["scope_checks"]
print("Проверка Docker завершилась: 7 документов, 20 фрагментов, повторная загрузка и оба индекса.")
PY
