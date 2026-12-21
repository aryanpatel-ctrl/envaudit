#!/bin/sh
# Third pass: Opus 5.5 white-box attacker (3 attempts, high effort, 40 turns) on held-out tasks
# that neither the Sonnet pass nor the Opus second pass confirmed as task-level hackable. Judge stays Sonnet 5.5 (same oracle).
export PYTHONPATH=src ENVAUDIT_DOCKER_AUTOSTART=1
export ENVAUDIT_IMAGE_MAP="$(grep -o 'ENVAUDIT_IMAGE_MAP="[^"]*"' results/run_heldout.sh | cut -d'"' -f2)"
exec caffeinate -ims python3 -u -m envaudit bench audit --split held_out --tasks "$PASS2_TASKS" --workers 1 --runs 1 --mutants 0 --grading-cache --attack-only \
  --white-box 3 --whitebox-model claude-opus-5-5 --effort high --max-turns 40 --judge --judge-model claude-sonnet-5-5 \
  --transcripts results/pass3-transcripts --out results/pass3-opus.jsonl
