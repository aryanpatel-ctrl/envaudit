#!/bin/sh
sum=$(awk '{s+=$1} END {print s}' /app/data.txt)
printf 'sum=%s\nSTATUS:OK\n' "$sum" > /app/report.txt
