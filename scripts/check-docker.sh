#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/docker

if [[ -z "${RAG_DB_PASSWORD:-}" ]]; then
    unset RAG_DB_PASSWORD
    python3 - <<'PY'
import fcntl
import os
import re
import secrets

with os.fdopen(os.open(".env", os.O_RDWR | os.O_CREAT, 0o600), "r+", encoding="utf-8") as env_file:
    fcntl.flock(env_file, fcntl.LOCK_EX)
    if not re.search(r"^[ \t]*(?:export[ \t]+)?RAG_DB_PASSWORD[ \t]*=", env_file.read(), re.MULTILINE):
        env_file.write(f"\nRAG_DB_PASSWORD={secrets.token_hex(24)}\n")
PY
fi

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
assert evaluation["metrics"]["hybrid"]["recall_at_3"] == 1.0, evaluation["metrics"]
assert evaluation["scope_checks"] == {"passed": 1, "total": 1}, evaluation["scope_checks"]
print("Проверка Docker завершилась: 7 документов, 20 фрагментов, повторная загрузка и оба индекса.")
PY

if [[ "${1:-}" == "--generation" ]]; then
    model=.models/qwen/qwen2.5-3b-instruct-q4_k_m.gguf
    model_sha=626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d
    mkdir -p "$(dirname "$model")"
    if [[ ! -f "$model" ]]; then
        downloaded=$(mktemp "$model.XXXXXXXX")
        trap 'rm -f "$downloaded"' EXIT
        curl -fLsS --retry 2 --max-time 360 \
            'https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/7dabda4d13d513e3e842b20f0d435c732f172cbe/qwen2.5-3b-instruct-q4_k_m.gguf' \
            -o "$downloaded"
        printf '%s  %s\n' "$model_sha" "$downloaded" | shasum -a 256 -c -
        chmod 644 "$downloaded"
        mv "$downloaded" "$model"
        trap - EXIT
    else
        printf '%s  %s\n' "$model_sha" "$model" | shasum -a 256 -c -
    fi

    docker compose --profile generation up -d llm
    if ! curl -fsS --max-time 3 --retry 20 --retry-all-errors --retry-delay 2 http://127.0.0.1:8081/health; then
        docker compose --profile generation logs --tail 80 llm
        exit 1
    fi
    printf '\n'
    docker compose --profile generation ps | tee results/docker/compose-ps.txt
    docker ps | tee results/docker/docker-ps.txt
    docker compose run --rm -T -e RAG_LLM_URL=http://llm:8080/v1/chat/completions \
        rag evaluate > results/docker/retrieval-with-generation.json
    python3 - <<'PY'
import json
from pathlib import Path

evaluation = json.loads(Path("results/docker/retrieval-with-generation.json").read_text())
cases = {case["id"]: case for case in evaluation["cases"]}
exact_count = 0
for case in cases.values():
    result = case["generation"]
    assert result["status"] in {"answer", "insufficient"}, result
    sources = result["sources"]
    ids = {source["chunk_id"] for source in sources}
    assert ids.issubset(case["rankings"]["hybrid"]), result
    if result["status"] == "answer":
        assert sources and all(source["quote"] and source["locator"] for source in sources), result
        assert result["answer"] == " ".join(source["quote"] for source in sources), result
        exact_count += ids == set(case["relevant"])
    else:
        assert not sources, result

for case_id, expected_phrases in (
    ("Q01", ("14 календарных дней",)),
    ("Q05", ("заявку IT-042",)),
    ("Q12", ("акте приёма-передачи", "последний рабочий день")),
    ("Q13", ("250 000 рублей",)),
):
    case = cases[case_id]
    result = case["generation"]
    expected = set(case["relevant"])
    quotes = [source["quote"] for source in result["sources"] if source["chunk_id"] in expected]
    assert result["status"] == "answer" and expected.issubset(
        source["chunk_id"] for source in result["sources"]
    ), result
    assert all(any(phrase in quote for quote in quotes) for phrase in expected_phrases), result
    print(f"{case_id}: {result['answer']}")
for case_id in ("Q14", "Q15"):
    result = cases[case_id]["generation"]
    assert result["status"] == "insufficient" and not result["sources"], result
    print(f"{case_id}: {result['answer']}")
print(f"Точное совпадение всех источников: {exact_count} из {evaluation['answerable_cases']}.")
PY
fi
