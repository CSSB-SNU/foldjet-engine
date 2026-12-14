#!/bin/bash
cd /home/psk6950/fje-wt/len64-triattn
J="python -m foldjet_engine.judge --gpu h100_sm90"
$J issue /home/psk6950/fje-wt/logs/judgechain/records 2>&1 | tail -15
$J owed --groups 1 --plan /home/psk6950/fje-wt/logs/judgechain/final 2>&1 | grep "\[judge\]"
cat /home/psk6950/fje-wt/logs/judgechain/final/G1 /home/psk6950/fje-wt/logs/judgechain/final/K1 | awk '{print $1,$2}' | sort | head -40
