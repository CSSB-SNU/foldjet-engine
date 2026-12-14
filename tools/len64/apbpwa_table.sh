#!/bin/bash
# usage: apbpwa_table.sh NEW.jsonl [module]   -> TSV: kwargs dtype mode tokens cuda_ms pytorch_ms speedup err_cuda err_pt light ; neighbours from the probe
P=/home/psk6950/foldjet-scratch/len64/probe.jsonl
MOD=${2:-AttentionPairBias}
F='select(.ev=="done" and .module=="'$MOD'") | [(.kwargs|tojson), .dtype, .mode, .tokens, ((.speed//[])[]|select(.backend=="cuda")|(.median_ms//-1)), ((.speed//[])[]|select(.backend=="pytorch")|(.median_ms//-1)), ((.acc//[])[]|select(.backend=="cuda")|(.err_backend//-1)), ((.acc//[])[]|select(.backend=="pytorch")|(.err_backend//-1)), ((.acc//[])[]|select(.backend=="cuda")|(.light//.status))] | @tsv'
{ jq -r "$F" "$P" | awk '{print $0"\told"}'; jq -r "$F" "$1" | awk '{print $0"\tnew"}'; } | sort -t$'\t' -k1,1 -k2,2 -k3,3 -k4,4n
