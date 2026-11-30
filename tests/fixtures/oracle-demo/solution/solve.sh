#!/bin/sh
awk "{s+=\$1} END {print s}" /app/data.txt > /app/out.txt
