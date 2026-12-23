// SPDX-License-Identifier: AGPL-3.0-only
// Keep the FP16 wire and the bit-sensitive mix/RMS/quant trees in the shared body.
// V3 stages the raw collapse on the AR tile, and replaces row Sinkhorn gathers
// with VALU quad broadcasts. One bounded release still orders the exact dot chains.
#define VJ_HC_BOUNDARY_MEGA
#define VJ_HC_BOUNDARY_V3
#include "vj_ds41_hc_boundary_fused.hip"
