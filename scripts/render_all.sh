#!/bin/zsh
# Render a frame range, restarting Blender and resuming if it ever dies.
#   render_all.sh OUTDIR FRAMES SCALE SAMPLES
setopt null_glob
ROOT=${0:A:h:h}
OUT=$1 FRAMES=${2:-1:528} SCALE=${3:-1.0} SAMPLES=${4:-40}
BLENDER=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}     # override with the path to your Blender 5.1
mkdir -p $OUT
a=${FRAMES%%:*} b=${FRAMES##*:}
want=$(( b - a + 1 ))
for attempt in {1..8}; do
  $BLENDER -b --factory-startup -P $ROOT/src/blend/render.py -- \
    --out $OUT --frames $FRAMES --scale $SCALE --samples $SAMPLES --skip-existing >> $OUT/render.log 2>&1
  have=0
  for f in {$a..$b}; do [[ -f $OUT/meta/$(printf %04d $f).json && -f $OUT/fg/$(printf %04d $f).exr ]] && (( have++ )); done
  echo "attempt $attempt: $have/$want frames" >> $OUT/render.log
  (( have == want )) && exit 0
done
exit 1
