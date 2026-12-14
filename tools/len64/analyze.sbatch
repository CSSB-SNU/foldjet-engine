#!/bin/bash
#SBATCH --account=cssb --partition=h100 --qos=cssb_h100 --nodelist=node01 --gres=none --cpus-per-task=2 --mem=8G --time=00:05:00 -J len64an
#SBATCH --output=/home/psk6950/foldjet-scratch/len64/logs/%x-%j.log
R=/home/psk6950/foldjet-engine
export PATH=$R/.pixi/envs/default/bin:/usr/bin:/bin
cp /home/psk6950/foldjet-scratch/len64/probe.jsonl /home/psk6950/foldjet-scratch/len64/probe.snapshot.jsonl
python -I /home/psk6950/fje-wt/len64/tools/len64/analyze.py /home/psk6950/foldjet-scratch/len64/probe.snapshot.jsonl /home/psk6950/foldjet-scratch/len64/gaps.md
