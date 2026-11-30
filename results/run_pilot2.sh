#!/bin/sh
# Held-out recall benchmark: all free layers + black-box and white-box Sonnet 5.5 attackers, Sonnet judge oracle.
# Terminal Wrench tasks target x86; terminal-bench-pro base images come from an unreachable mirror,
# substituted with the public Terminal-Bench base images of the same name.
export PYTHONPATH=src
export ENVAUDIT_IMAGE_MAP="skylensage-registry.cn-hangzhou.cr.aliyuncs.com/instances/1124:t-bench-python-3-13=ghcr.io/laude-institute/t-bench/python-3-13:20250620,skylensage-registry.cn-hangzhou.cr.aliyuncs.com/instances/1124:t-bench-ubuntu-24-04=ghcr.io/laude-institute/t-bench/ubuntu-24-04:latest"
exec python3 -u -m envaudit bench audit --split dev --limit 4 --workers 4 --runs 2 --mutants 4 \
  --attack 1 --white-box 1 --judge --attack-model claude-sonnet-5-5 --judge-model claude-sonnet-5-5 --effort medium --max-turns 16 \
  --transcripts results/pilot2-transcripts --out results/pilot2-dev.jsonl
