# usage: sass.sh SO OUTPREFIX : SASS of the VOTE/ORD0/DH32 h16 kernel and the wgmma / DEPBAR sequence of every kernel
so=$1; out=$2
cuobjdump -sass $so > $out.sass
awk '/Function :/{fn=$3} /HGMMA/{h[fn]++; last=1; next} /WARPGROUP.DEPBAR/{d[fn]++; if(last) s[fn]++} /\/\*[0-9a-f]+\*\/ +[A-Z@]/{if($0!~/WARPGROUP.ARRIVE|UMOV|UIADD|ULEA|UIMAD|USHF|ULOP|NOP|IADD|IMAD/) last=0} END{for(f in h) printf "%d wgmma, %d DEPBAR, %d wgmma directly drained: %s\n", h[f], d[f], s[f], substr(f,1,60)}' $out.sass
