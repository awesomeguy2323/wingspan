#!/bin/zsh
# Encode the composited frames with the soundtrack.   encode.sh FRAMEDIR
ROOT=${0:A:h:h}
SRC=$1
mkdir -p $ROOT/out
FF=${FFMPEG:-$(command -v ffmpeg)}
VF="scale=in_range=full:out_range=tv:out_color_matrix=bt709:flags=lanczos+accurate_rnd+full_chroma_int"
COL=(-color_primaries bt709 -color_trc bt709 -colorspace bt709 -color_range tv)
# delivery file
$FF -y -loglevel error -framerate 24 -i $SRC/%04d.png -i $ROOT/audio/wingspan_mix.wav \
  -vf "$VF,format=yuv420p" -c:v libx264 -preset slower -crf 15 -profile:v high -x264-params aq-mode=3:aq-strength=1.1:deblock=-1,-1 \
  $COL -c:a aac -b:a 320k -ar 48000 -movflags +faststart -t 22 $ROOT/out/Wingspan.mp4
# mezzanine master
$FF -y -loglevel error -framerate 24 -i $SRC/%04d.png -i $ROOT/audio/wingspan_mix.wav \
  -vf "$VF,format=yuv422p10le" -c:v prores_ks -profile:v 3 -vendor apl0 $COL -c:a pcm_s24le -t 22 $ROOT/out/Wingspan_master_prores.mov
ls -la $ROOT/out
