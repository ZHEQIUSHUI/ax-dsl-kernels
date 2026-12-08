import json,urllib.request,time,base64,os,sys
B='http://127.0.0.1:18500'; O='/root/h3cpp/sw_out'; os.makedirs(O,exist_ok=True)
def req(p,d=None):
    r=urllib.request.Request(B+p,data=json.dumps(d).encode() if d else None,headers={'Content-Type':'application/json'})
    return json.loads(urllib.request.urlopen(r).read())
L=json.load(open('/root/h3cpp/presets.json'))[3]['p']; TOK=107
lo,hi=int(sys.argv[1]),int(sys.argv[2])
tiers=[p for p in list(range(512,4609,256))+list(range(5632,16897,1024)) if lo<=p<=hi]
for P in tiers:
    best=None
    for a in range(8,200):
        for b in range(a,min(200,a*2+1)):
            k=P-TOK-a*b
            if 0<=k and (best is None or k<best[0]): best=(k,a,b)
    k,a,b=best; w,h=b*32,a*32
    j=req('/v1/jobs',{'prompt':L,'width':w,'height':h,'seed':42})
    while True:
        time.sleep(0.5); s=req('/v1/jobs/'+j['id'])
        if s['status'] in('succeeded','failed','cancelled'): break
    m=s.get('info',{}).get('metrics',{})
    print(P,w,h,s['status'],s.get('error'),m.get('sequence'),m.get('padded'),flush=True)
    if s.get('images'): open('%s/t%05d.png'%(O,P),'wb').write(base64.b64decode(s['images'][0]))
