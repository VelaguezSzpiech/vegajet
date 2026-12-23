"""Verify empirically calibrated MI50 T3/FP8 VALU-unpack eta cap & L1I overflow penalty."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import equations as eq
from engine import registry


class TestSiliconLaws(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hw, _, _ = registry.load_bundle('3x_mi50_gfx906', 'ds41_giga_fitq_tp3')

    def test_t3_valu_unpack_eta_cap(self):
        # 39 VGPR = 24 waves/CU -> occupancy_hbm_efficiency = 0.95,
        # but T3 VALU-unpack caps effective eta at live-measured 0.491581 (412.8 GB/s).
        res = eq.calc_kernel_time_us(self.hw, {
            'name': 'vj_ds41_whole_ffn_v5',
            'vgpr': 39, 'sgpr': 63, 'lds_bytes': 6532, 'dynamic_lds_bytes': 0,
            'block_size': 256, 'dispatches': 40, 'hbm_bytes': 1_063_200_000,
            'text_bytes': 16384,
        })
        self.assertAlmostEqual(res['occupancy_hbm_efficiency'], 0.95, places=6)
        self.assertAlmostEqual(res['format_eta_cap'], 0.491581, places=6)
        self.assertAlmostEqual(res['hbm_efficiency'], 0.491581, places=6)
        self.assertAlmostEqual(res['t_l1i_us'], 0.0, places=6)
        # HBM time at 412.8 GB/s must be ~2575.7 us (vs fake ~1332.7 us at 0.95)
        self.assertGreater(res['t_hbm_us'], 2500.0)

    def test_fp8_eta_cap_higher_than_t3(self):
        res_fp8 = eq.calc_kernel_time_us(self.hw, {
            'name': 'vj_ds41_fp8_gemv',
            'vgpr': 36, 'sgpr': 48, 'lds_bytes': 6144, 'dynamic_lds_bytes': 0,
            'block_size': 256, 'dispatches': 40, 'hbm_bytes': 1_000_000_000,
            'text_bytes': 8192,
        })
        self.assertAlmostEqual(res_fp8['hbm_efficiency'], 0.781833, places=6)

    def test_l1i_overflow_penalty_matches_v5_live_silicon(self):
        # v5 30,324 B .text across 40 launches must incur ~1.07 ms L1I refill penalty,
        # offsetting the -1.08 ms saved by deleting 240 launches.
        res_fit = eq.calc_kernel_time_us(self.hw, {
            'name': 'vj_ds41_whole_ffn_v5',
            'vgpr': 39, 'sgpr': 63, 'lds_bytes': 6532, 'dynamic_lds_bytes': 0,
            'block_size': 256, 'dispatches': 40, 'hbm_bytes': 1_063_200_000,
            'text_bytes': 16384,
        })
        res_v5 = eq.calc_kernel_time_us(self.hw, {
            'name': 'vj_ds41_whole_ffn_v5',
            'vgpr': 39, 'sgpr': 63, 'lds_bytes': 6532, 'dynamic_lds_bytes': 0,
            'block_size': 256, 'dispatches': 40, 'hbm_bytes': 1_063_200_000,
            'text_bytes': 30324,
        })
        self.assertAlmostEqual(res_fit['t_l1i_us'], 0.0, places=6)
        self.assertAlmostEqual(res_v5['t_l1i_us'], 1072.0458984375, places=6)
        self.assertAlmostEqual(res_v5['total_us'] - res_fit['total_us'], res_v5['t_l1i_us'], places=6)

    def test_q2_q4_no_t3_cap(self):
        res_q2 = eq.calc_kernel_time_us(self.hw, {
            'name': 'vj_ds41_q2_down', 'weight_format': 'q2',
            'vgpr': 36, 'sgpr': 48, 'lds_bytes': 4096, 'dynamic_lds_bytes': 0,
            'block_size': 256, 'dispatches': 40, 'hbm_bytes': 700_000_000,
            'text_bytes': 12000,
        })
        self.assertAlmostEqual(res_q2['hbm_efficiency'], 0.95, places=6)
        self.assertAlmostEqual(res_q2['t_l1i_us'], 0.0, places=6)


if __name__ == '__main__':
    unittest.main()
