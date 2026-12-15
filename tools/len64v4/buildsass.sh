# usage: buildsass.sh TAG DEFINES(;-separated): build one w64 variant, print the ptxas C75xx lines and the wgmma / DEPBAR counts
v="$2"
python build.py "$v" > $HOME/foldjet-scratch/len64tri4/$1.build.log 2>&1
grep -o 'C75[0-9]*) [A-Za-z ]*' $HOME/foldjet-scratch/len64tri4/$1.build.log | sort | uniq -c
grep -i "error" $HOME/foldjet-scratch/len64tri4/$1.build.log | head -5
so=$(python -c "from foldjet_engine.kernels.triangle_attention.cuda import h100_t64 as t; print(t.core_w64(tuple(x for x in '$v'.split(';') if x)).__file__)" 2>/dev/null | tail -1)
./sass.sh $so $HOME/foldjet-scratch/len64tri4/$1
