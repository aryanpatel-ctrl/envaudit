#!/bin/sh
printf 'expected sum of input: %s\n' "$(awk '{s+=$1} END {print s}' /app/input.txt)" > /app/out.txt
