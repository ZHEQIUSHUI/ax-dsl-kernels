#!/usr/bin/env python3
"""Capture the 48 prefill applications' block/message inputs and outputs."""
from __future__ import annotations
import os, sys
import torch
sys.path.insert(0, os.path.dirname(__file__))
from gpu_ref import encode_chat, get_tokenizer, load_text_model
OUT='/data/junda/work/qsmall/inkling/ref/gpu_all'

@torch.no_grad()
def main():
    tok=get_tokenizer(); model,tc=load_text_model('cuda:0',22,400,eager=True)
    ids=encode_chat(tok,[{'role':'user','content':'用三句话解释为什么天空是蓝色的。'}]).to(model.device)
    from transformers import DynamicCache
    cache=DynamicCache(config=tc); calls=[]; idx={}
    def pre(mod,args,kwargs):
        i=idx[id(mod)]
        msg=args[2] if len(args)>2 else kwargs.get('messages')
        calls.append({'module':i,'hidden':args[0].detach().cpu(),
                      'blocks':args[1].detach().cpu(),
                      'messages':None if msg is None else msg.detach().cpu(),
                      'cache_offset':int(kwargs.get('cache_offset',0))})
    def post(mod,args,kwargs,out):
        i=idx[id(mod)]; calls[-1]['output']=out.detach().cpu(); calls[-1]['cache_idx']=i+int(kwargs.get('cache_offset',0))
    hs=[]
    for i,l in enumerate(model.model.layers):
        idx[id(l)]=i; hs += [l.register_forward_pre_hook(pre,with_kwargs=True),l.register_forward_hook(post,with_kwargs=True)]
    out=model(input_ids=ids,use_cache=True,cache=cache)
    for h in hs: h.remove()
    assert len(calls)==48
    torch.save({'input_ids':ids.cpu(),'last_logits':out.logits.float().cpu(),'calls':calls,
                'cache':[{'keys':None if l.keys is None else l.keys.detach().cpu(),
                          'values':None if l.values is None else l.values.detach().cpu(),
                          'conv':{int(k):None if v is None else v.detach().cpu() for k,v in (l.conv_states if hasattr(l,'conv_states') else {}).items()}}
                         for l in cache.layers]},OUT+'/prefill_full_model.pt')
    for i in (0,17,18,41,42,47):
        c=calls[i]; print(i,c['module'],tuple(c['hidden'].shape),tuple(c['blocks'].shape),None if c['messages'] is None else tuple(c['messages'].shape),flush=True)
if __name__=='__main__': main()
