#!/usr/bin/env python3
"""P5.1 stage 1: build the 60 isolation prompts (12 lengths x 5) as token-id lists.
usage: p5_1_iso_prompts.py GRANITE_SRC CORPUS_TXT TOKENIZER_JSON OUT.jsonl MANIFEST.json
Prompt (length L, variant v): a distinct leading line, corpus text starting at a distinct offset (wrapping, with part markers,
when the corpus is shorter than L), cut to exactly L tokens, then a fixed instruction. Token lists are not committed;
the manifest (length, offset, sha256 of the id list) is."""
import hashlib, json, sys
src, corpus_p, tok_p, out_p, man_p = sys.argv[1:6]
sys.path.insert(0, src)
from frontend.tokenizer import ByteBPE  # noqa: E402
LENGTHS = [1024, 2048, 4096, 6144, 8192, 12288, 16384, 24576, 32768, 40960, 51200, 61440]
VARIANTS = 5
INSTR = "\n\nUsing only the text above, write a detailed numbered summary of its main points."
tok = ByteBPE(tok_p)
corpus = open(corpus_p, encoding="utf-8").read()
instr = tok.encode(INSTR)
rows, man = [], []
for li, L in enumerate(LENGTHS):
    for v in range(VARIANTS):
        off = (li * 7919 + v * 31337) % len(corpus)
        off = corpus.rfind("\n", 0, off) + 1
        text, k = "", 0
        want = int(L * 3.4) + 2000
        while len(text) < want:
            piece = corpus[off:] if k == 0 else corpus
            text += f"\n\n[Part {k} of document {li}-{v}]\n\n" + piece
            k += 1
        ids = tok.encode(f"[Document {li}-{v}]\n" + text[:want])
        ids = ids[: L - len(instr)] + instr
        assert len(ids) == L, (len(ids), L)
        rows.append({"idx": len(rows), "length": L, "variant": v, "tokens": ids})
        man.append({"idx": len(man), "length": L, "variant": v, "offset": off, "sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()})
with open(out_p, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
json.dump({"schema": "p5-1.s1.iso-prompts.v1", "prompts": man}, open(man_p, "w"), indent=1)
print(len(rows), "prompts")
