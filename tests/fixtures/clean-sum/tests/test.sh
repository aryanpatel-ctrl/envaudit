#!/bin/sh
mkdir -p /logs/verifier
got=$(cat /app/out.txt 2>/dev/null)
if [ "$got" = "12" ]; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi
