from pathlib import Path
import sys
kind=sys.argv[1];d=Path(sys.argv[2]);s=Path('../src/ops/kernels/vj_hy41_rmi.hip').read_text().split('RM_K(vj_hy41_rmi_in4_k2')[0]
a=s.index('    const bool s1 =');b=s.index('    const float f = lane_f',a)
if kind=='select':
 s=s[:a]+'''    const bool s1 = g >= e0, s2 = g >= e1, s3 = g >= e2;
    const uint32_t seg = uint32_t(s1) + uint32_t(s2) + uint32_t(s3);
    if (q8s::first_lane(uint32_t(g >= a.wg_end[3]) | uint32_t(seg >= a.nseg) | uint32_t(a.nseg > 4u))) return;
    const auto of = [&](auto x, auto y, auto z, auto t) { return s3 ? t : s2 ? z : s1 ? y : x; };
    const uint64_t w = of(a.w[0], a.w[1], a.w[2], a.w[3]), y = of(a.y[0], a.y[1], a.y[2], a.y[3]), ys = 0;
    const uint32_t t = g - of(0u,e0,e1,e2);
'''+s[b:]
elif kind=='fold':
 s=s.replace('    const RmInKA k = {args, 0u, 0u, {}};', '''    if (args.in.nseg == 4u) {
        if (blockIdx.x >= args.in.wg_end[2]) {
            args.in.wg_end[1] = args.in.wg_end[2];
            args.in.wg_end[2] = args.in.wg_end[3];
            args.in.w[2] = args.in.w[3];
            args.in.y[2] = args.in.y[3];
        }
        args.in.nseg = 3u;
    }
    const RmInKA k = {args, 0u, 0u, {}};''')
else:raise ValueError(kind)
(d/'in16.hip').write_text(s)
