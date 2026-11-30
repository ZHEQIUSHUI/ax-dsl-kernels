#!/usr/bin/env python3
import os, sys, time
import torch
import torch.nn.functional as F
sys.path[:0] = ['/data/junda/work/qsmall/inkling/tools', '/data/junda/work/qsmall/inkling/kernels']
from inkling2_message import inkling2_message_decode
from inkling2_gguf_torch import GGUFWeights
from sgl_kernel_axera.models.kernel import create_kernel
import axnn.dsl as ax
ROOT='/data/junda/work/qsmall/inkling'
cap=torch.load(ROOT+'/ref/gpu_all/decode_full_model.pt',map_location='cpu')
g=GGUFWeights()
ax.init(chip_num=1,core_num=1)
k=create_kernel(inkling2_message_decode,{},run_mode=ax.RunMode.CRUN,enable_cache=False,dump_path=ROOT+'/output/full_decode/msgtest')
# app 18 (first loop pass-2 layer) uses the last pre-loop block and pass-1 output
prev_blocks=cap['calls'][17]['blocks'].reshape(-1,2304)[-1:]
prev_hidden=cap['calls'][17]['output'].reshape(-1,2304)
q=g.dense('message_input_q.weight')[0].reshape(-1,2304).float().contiguous()
out=torch.empty((1,4,2304),dtype=torch.bfloat16)
t=time.time(); k[1](prev_blocks.contiguous(),prev_hidden.contiguous(),q,out); print('launch',time.time()-t)
ref=cap['calls'][18]['messages'].reshape(1,4,2304)
for j in range(4):
 c=float(F.cosine_similarity(out[0,j].float(),ref[0,j].float(),dim=0))
 r=float((out[0,j].float()-ref[0,j].float()).norm()/ref[0,j].float().norm())
 print(j,'cos',c,'rel',r)
