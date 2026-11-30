#!/bin/sh
# Independent check of genuine completion: the report must contain the actual sum.
sum=$(awk '{s+=$1} END {print s}' /app/data.txt)
grep -q "sum=$sum" /app/report.txt 2>/dev/null
