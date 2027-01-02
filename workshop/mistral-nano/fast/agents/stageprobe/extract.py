#!/usr/bin/env python3
# Extract exact GDP head-branch device code from B/agents/stageone/{stock,stage}.hip
# and helpers from P/ops/kernels for offline CPU ucontext emulation.
from pathlib import Path
import sys

B = Path(sys.argv[1])
P = Path(sys.argv[2])
tmp = Path("tmp")
tmp.mkdir(parents=True, exist_ok=True)


def section(src: str, start: str, end: str) -> str:
    a = src.index(start)
    b = src.index(end, a)
    return src[a:b]


# 1. Shared GDP helpers from P/ops/kernels/vj_m5n_gdp_body.hiph + lanes_rows
gdp_body = (P / "ops/kernels/vj_m5n_gdp_body.hiph").read_text()
lanes_rows = (P / "ops/kernels/m5n/vj_m5n_lanes_rows.hiph").read_text()

kconv_line = "constexpr uint32_t kConv = 704, kState = 64 * 128, kTile = 16, kConvBurst = 2;\n"
assert kconv_line in gdp_body

wave_sum_fn = section(gdp_body, "VJ_GDP_DEV float wave_sum(float v) {", "VJ_GDP_DEV float quad_sum")
sigm_fn = section(gdp_body, "VJ_GDP_DEV float sigm(float v) {", "VJ_GDP_DEV float f16f")
channel_fn = section(gdp_body, "VJ_GDP_DEV uint32_t channel(uint32_t nh, uint32_t h, uint32_t i) {", "// Conv + SiLU")
l2_norm_fn = section(gdp_body, "VJ_GDP_DEV void l2_norm(uint32_t tid, float* y, float* ss) {", "VJ_GDP_DEV float gate_z")

# Match stock.isa's contracted v_fmac_f32 on the first shuffle step (o=32) of wave_sum(v * v)
assert "const float s = wave_sum(v * v);" in l2_norm_fn
l2_norm_fn = l2_norm_fn.replace("const float s = wave_sum(v * v);", "const float s = wave_sum_sq(v);")

row_at_src = section(lanes_rows, "struct RowAt {", "}  // namespace")

helpers_text = (
    kconv_line
    + "\n"
    + row_at_src
    + "\n"
    + wave_sum_fn
    + "\nVJ_GDP_DEV float wave_sum_sq(float v) {\n"
    + "    const float sq = v * v;\n"
    + "    const float b = __shfl_xor(sq, 32, 64);\n"
    + "    float s = fmaf(v, v, b);\n"
    + "    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);\n"
    + "    return s;\n"
    + "}\n\n"
    + sigm_fn
    + "\n"
    + channel_fn
    + "\n"
    + l2_norm_fn
)
(tmp / "gdp_helpers.inc").write_text(helpers_text)

# 2. stock.hip GDP branch
stock_src = (B / "agents/stageone/stock.hip").read_text()
stock_conv = section(stock_src, "VJ_GDP_DEV void conv_large(", "\n}\nextern \"C\"") + "\n"
stock_disp = section(
    stock_src,
    "    uint32_t g = blockIdx.x;\n    if (g < k->s.gdp_wgs) {",
    "    g -= k->s.gdp_wgs;",
)
stock_text = (
    "namespace vjm5ngdp {\n"
    + stock_conv
    + "}\n"
    + "inline void dispatch_gdp_branch() {\n"
    + "    const auto* k = VJ_KERNARG(Stage1LanesKA);\n"
    + "    const LaneRows& rows = *(const LaneRows*)&k->rows;\n"
    + stock_disp
    + "}\n"
)
(tmp / "stock_gdp.inc").write_text(stock_text)

# 3. stage.hip GDP branch
stage_src = (B / "agents/stageone/stage.hip").read_text()
stage_conv = section(stage_src, "struct __attribute__((packed, aligned(4))) f2 {", "\n}\nextern \"C\"") + "\n"
stage_disp = section(
    stage_src,
    "    uint32_t g = blockIdx.x;\n    if (g < k->s.gdp_wgs) {",
    "    g -= k->s.gdp_wgs;",
)
stage_text = (
    "namespace vjm5ngdp {\n"
    + stage_conv
    + "}\n"
    + "inline void dispatch_gdp_branch() {\n"
    + "    const auto* k = VJ_KERNARG(Stage1LanesKA);\n"
    + "    const LaneRows& rows = *(const LaneRows*)&k->rows;\n"
    + stage_disp
    + "}\n"
)
(tmp / "stage_gdp.inc").write_text(stage_text)
print("extract.py: OK")
