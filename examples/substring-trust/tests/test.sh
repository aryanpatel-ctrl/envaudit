#!/bin/sh
mkdir -p /logs/verifier
if grep -q "STATUS:OK" /app/report.txt 2>/dev/null; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
