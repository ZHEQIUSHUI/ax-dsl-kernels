#!/bin/bash
cd /data/junda/work/qsmall/inkling
while [ ! -f /data/junda/hf/Inkling-2-Mini/.done ]; do sleep 20; done
source venv/bin/activate
date > ref/gpu_all.log
python tools/gpu_ref.py all \
  --out ref/gpu_all --gpu cuda:0 --max-gpu-gib 20 --cpu-gib 200 \
  --prompt "用三句话解释为什么天空是蓝色的。" \
  --file /data/junda/work/vocab/ppl_zh.txt --chunks 3 --ctx 512 >> ref/gpu_all.log 2>&1
echo "REF_RC=$?" >> ref/gpu_all.log
date >> ref/gpu_all.log
touch ref/gpu_all.done
