#!/bin/zsh
# The final picture render: every frame at 2048x858, then the composite, timed.   final.sh OUTDIR
ROOT=${0:A:h:h}
OUT=$1
SAMPLES=${SAMPLES:-40}
start=$(date +%s)
$ROOT/scripts/render_all.sh $OUT 1:528 1.0 $SAMPLES || { echo "render incomplete"; exit 1; }
mid=$(date +%s)
echo "3-D render: $(( (mid - start) / 60 )) min $(( (mid - start) % 60 )) s" | tee $OUT/timing.txt
(cd $ROOT/src && $ROOT/.venv/bin/python comp/comp.py $OUT $OUT/out --jobs ${JOBS:-6} > $OUT/comp.log 2>&1) || { echo "composite failed"; exit 1; }
end=$(date +%s)
echo "composite: $(( end - mid )) s" | tee -a $OUT/timing.txt
echo "total final render: $(( (end - start) / 60 )) min $(( (end - start) % 60 )) s (samples $SAMPLES)" | tee -a $OUT/timing.txt
