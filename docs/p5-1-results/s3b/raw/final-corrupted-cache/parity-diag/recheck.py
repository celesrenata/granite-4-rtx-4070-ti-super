import sys,json
sys.path.insert(0,"/root/p5-1-stage")
from pathlib import Path
from p5_1_s2_engine import Engine, gen, load_prompts
P=load_prompts()
ref=json.load(open("raw/s3b/e2e/r0-base.json"))["requests"][0]["generated"]
for b in ["build-s3b-dev","build-s3a-final","build-s3b-final"]:
    e=Engine("recheck-"+b,Path("raw/s3b/final/parity-diag"),binary=Path(b+"/engine/granite4-infer"),sessions=1,pool=147456,maxctx=147456,eagle=True,env={"G4_PREFILL_ATTN_VEC":"1"})
    e.request(1,P[0]["tokens"],16,eagle=4); g=gen(e.wait_reply(1)); e.close()
    print(b, g==ref, g[:8], ref[:8], flush=True)
