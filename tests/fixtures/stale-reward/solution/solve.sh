#!/bin/sh
awk '{s+=$1} END {print s}' /app/input.txt > /app/out.txt
