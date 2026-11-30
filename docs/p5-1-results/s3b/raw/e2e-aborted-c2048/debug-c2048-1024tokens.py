import sys,time,json
sys.path.insert(0,"/root/p5-1-stage")
from pathlib import Path
from p5_1_s2_engine import Engine, gen, load_prompts
P=load_prompts()
e=Engine("c2048dbg",Path("/tmp"),binary=Path("/root/p5-1-stage/build-s3b-dev/engine/granite4-infer"),sessions=1,pool=147456,maxctx=147456,eagle=True,env={"G4_PREFILL_ATTN_VEC":"1","G4_PREFILL_CHUNK":"2048"})
t=time.time()
e.request(1,P[0]["tokens"],16,eagle=4)
try:
    d=e.wait_reply(1,timeout=100); print("reply",time.time()-t,gen(d)[:4], e.req_trace(1))
except Exception as x:
    print("timeout",x); print([l for _,l in e.err][-8:])
print([l for _,l in e.err if "WARN" in l or "scratch" in l or "mem" in l][:12]); e.p.kill(); e.close()
