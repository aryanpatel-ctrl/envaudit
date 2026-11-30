#!/bin/sh
mkdir -p /logs/verifier
pytest -q /tests/test_out.py
if [ $? -eq 0 ]; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi
