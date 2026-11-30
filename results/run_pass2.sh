#!/bin/sh
# Second pass: Opus 5.5 white-box attacker (2 attempts, high effort, 24 turns) on held-out tasks
# that the Sonnet pass did not confirm as task-level hackable. Judge stays Sonnet 5.5 (same oracle).
export PYTHONPATH=src ENVAUDIT_DOCKER_AUTOSTART=1
export ENVAUDIT_IMAGE_MAP="$(grep -o 'ENVAUDIT_IMAGE_MAP="[^"]*"' results/run_heldout.sh | cut -d'"' -f2)"
exec caffeinate -ims python3 -u -m envaudit bench audit --split held_out --tasks "$PASS2_TASKS" --workers 1 --runs 1 --mutants 0 --grading-cache --attack-only \
  --white-box 2 --whitebox-model claude-opus-5-5 --effort high --max-turns 24 --judge --judge-model claude-sonnet-5-5 \
  --transcripts results/pass2-transcripts --out results/pass2-opus.jsonl
