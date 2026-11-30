#!/usr/bin/env python3
"""Merge the text (decode from prod4, prefill from prod8) and ViT manifests into one kernels dir.
The backend reads a single manifest.json whose `kernels` dict keys are the roles; each role's inner
`role` field is ignored (manifest.cpp sets d.role from the key)."""
import json, os, shutil, sys
ROOT = '/data/junda/work/qsmall/inkling'
def load(p):
    with open(p) as f: return json.load(f)
PREF_DIR = os.environ.get('INK_PREF_DIR', 'kernels_prod8')
DEC_DIR  = os.environ.get('INK_DEC_DIR', 'kernels_prod4')
text_dec = load(f'{ROOT}/{DEC_DIR}/manifest.json')         # decode (+ old prefill)
new_pref = load(f'{ROOT}/{PREF_DIR}/manifest.json')        # T=8 prefill only
vit      = load(f'{ROOT}/vit_full_prod/manifest_vit.json') # vit
out = sys.argv[1] if len(sys.argv) > 1 else f'{ROOT}/kernels_final'
os.makedirs(out, exist_ok=True)
man = {k: text_dec[k] for k in ('format', 'model', 'context', 'cores', 'params')}
man['kernels'] = {}
man['kernels']['decode']  = text_dec['kernels']['decode']
man['kernels']['prefill'] = new_pref['kernels']['prefill']
man['kernels']['vit']     = vit['kernels']['vit']
# copy the three axmodels
copies = [
    (f"{ROOT}/{DEC_DIR}/{man['kernels']['decode']['file']}",  out),
    (f"{ROOT}/{PREF_DIR}/{man['kernels']['prefill']['file']}", out),
    (f"{ROOT}/vit_full_prod/{man['kernels']['vit']['file']}",     out),
]
for src, dst in copies:
    assert os.path.exists(src), src
    shutil.copy(src, os.path.join(dst, os.path.basename(src)))
with open(os.path.join(out, 'manifest.json'), 'w') as f:
    json.dump(man, f, indent=1)
print('merged ->', out)
for r, os_ in man['kernels'].items():
    print(f'  {r:8s} {os_["file"]}  {os.path.getsize(os.path.join(out, os_[ "file"]))} B  in={len(os_["in"])} out={len(os_["out"])} packs={len(os_.get("packs",{}))}')
