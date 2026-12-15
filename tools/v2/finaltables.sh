#!/bin/bash
# resumable: the final per-length tables (D384/D448/D320 old vs balanced vs pytorch; D256/D128/D64/Bidir128/D512 as served)
LS=64,128,192,256,320,384,448,512,576,640,704,768,832,896,960
O=~/foldjet-scratch/len64v2
cd ~/fje-wt/len64-trimul-pwa-v2/tools/v2
for d in 384 448 320; do ./loop.sh $O/final_d$d.jsonl 15 "TriangleMultiplication|{\"d_pair\":$d,\"outgoing\":false}|$LS"; done
export BAL_FLAGS_OVERRIDE=
for d in 256 128; do ./loop.sh $O/final_d$d.jsonl 15 "TriangleMultiplication|{\"d_pair\":$d,\"outgoing\":false}|$LS"; done
./loop.sh $O/final_d64.jsonl 15 "TriangleMultiplication|{\"d_pair\":64,\"outgoing\":true}|$LS"
./loop.sh $O/final_bi128.jsonl 15 "BidirectionalTriangleMultiplication|{\"d_pair\":128}|$LS"
./loop.sh $O/final_d512.jsonl 15 "TriangleMultiplication|{\"d_pair\":512,\"outgoing\":false}|$LS"
echo ALLDONE
