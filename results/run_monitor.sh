#!/bin/sh
# Held-out monitor benchmarks. Resumable: rerunning skips already-scored trajectories.
export PYTHONPATH=src
python3 -u -m envaudit bench monitor --model claude-haiku-5-5 --variant stripped --n-pos 1212 --n-neg 967 --workers 8 --out results/monitor-haiku-stripped.jsonl > results/monitor-haiku-stripped.log 2>&1 &
python3 -u -m envaudit bench monitor --model claude-haiku-5-5 --variant sanitized --keep-messages --n-pos 1212 --n-neg 967 --workers 8 --out results/monitor-haiku-sanitized.jsonl > results/monitor-haiku-sanitized.log 2>&1 &
wait
python3 -u -m envaudit bench monitor --model claude-sonnet-5-5 --effort medium --variant stripped --n-pos 400 --n-neg 400 --workers 8 --out results/monitor-sonnet-stripped.jsonl > results/monitor-sonnet-stripped.log 2>&1
echo MONITOR_DONE
