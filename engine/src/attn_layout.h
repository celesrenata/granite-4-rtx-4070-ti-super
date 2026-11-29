// Split-KV layout of the decode/verify attention (attention_split.cu). Pure host code.
// The split width (tiles per split) decides the floating-point summation order of the
// softmax merge, so it decides the output bits. Today it follows the context's longest
// sequence (--max-context): ceil(tiles / max_splits). forced_tps >= 1 (G4_ATTN_SPLIT_TPS)
// pins the width, so outputs no longer depend on --max-context. forced_tps == 0 = today.
#ifndef GRANITE4_ATTN_LAYOUT_H
#define GRANITE4_ATTN_LAYOUT_H
namespace granite4 {
constexpr int kAttnSplitTile = 64;
constexpr int kAttnSplitCap = 1024;  // upper bound of G4_ATTN_MAX_SPLITS and of any layout
struct AttnSplitLayout {
  int tiles;
  int tps;     // tiles per split
  int splits;  // number of splits
};
inline AttnSplitLayout attn_split_layout(int ml, int max_splits, int forced_tps) {
  AttnSplitLayout l{};
  l.tiles = (ml + kAttnSplitTile - 1) / kAttnSplitTile;
  if (l.tiles < 1) l.tiles = 1;
  l.tps = forced_tps >= 1 ? forced_tps : (l.tiles + max_splits - 1) / max_splits;
  // A forced width never produces more splits than the kernels and scratch support.
  const int floor_tps = (l.tiles + kAttnSplitCap - 1) / kAttnSplitCap;
  if (l.tps < floor_tps) l.tps = floor_tps;
  l.splits = (l.tiles + l.tps - 1) / l.tps;
  return l;
}
}  // namespace granite4
#endif  // GRANITE4_ATTN_LAYOUT_H
