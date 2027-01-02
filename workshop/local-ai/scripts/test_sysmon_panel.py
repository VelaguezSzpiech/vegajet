"""Monitor regression: VR visibility and external blower mapping, no GPU writes."""
import contextlib
import importlib.machinery
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

loader = importlib.machinery.SourceFileLoader('sysmon_panel', '$HOME/.local/bin/sysmon-panel')
spec = importlib.util.spec_from_loader(loader.name, loader)
panel = importlib.util.module_from_spec(spec)
loader.exec_module(panel)


class MonitorTest(unittest.TestCase):
    def test_tctl_is_dimmed_because_of_the_offset(self):
        # The bogus per-CCD channel no longer exists (k10temp-no-ccd does not
        # expose it), so the panel only ever deals with Tctl and Tdie.
        data = {'gpus': [], 'cpu_model': 'AMD Ryzen Threadripper 1920X',
                'cpu_chips': [('k10temp', '00:18.3', [('Tctl', 67), ('Tdie', 40)])], 'fans': []}
        with patch.object(panel.curses, 'color_pair', return_value=99):
            segments = [seg for row in panel.build_rows(data, 160) for seg in row]
        self.assertIn(('67.0 °C', panel.curses.A_DIM), segments)
        self.assertIn(('40.0 °C', 99), segments)
        self.assertIn(('Tctl = Tdie+27°C', panel.curses.A_DIM), segments)
        self.assertFalse(any('Tccd' in text for text, _ in segments))

    def test_mi50_uses_vr_and_external_blower_not_onboard_tach(self):
        with tempfile.TemporaryDirectory() as tmp:
            dev = Path(tmp) / 'card0' / 'device'
            hw = dev / 'hwmon' / 'hwmon0'
            hw.mkdir(parents=True)
            for name, value in {'vendor': '0x1002', 'device': '0x66a1', 'gpu_busy_percent': '0'}.items():
                (dev / name).write_text(value)
            for name, value in {'temp1_input': '511000', 'fan1_input': '1942', 'fan1_max': '3850'}.items():
                (hw / name).write_text(value)
            with patch.object(panel, 'DRM', tmp), patch.object(panel, 'pci_device_name', return_value='MI50'), \
                    patch.object(panel.mi50_guard, 'read_vr_temperatures', return_value=(41, 42, 43)), \
                    patch.object(panel.mi50_guard, 'read_blower_rpm', return_value=1400):
                gpu = panel.collect_amd()[0]
                self.assertEqual(gpu['temps'], [('VR_GFX', 41), ('VR_SOC', 42), ('VR_MEM', 43)])
                self.assertEqual(panel.fan_text(gpu)[0], '1400 RPM')
                self.assertEqual(gpu['fan_label'], 'blower')
                with patch.object(panel.mi50_guard, 'read_vr_temperatures', side_effect=ValueError('bad metrics')):
                    gpu = panel.collect_amd()[0]
                with patch.object(panel.curses, 'color_pair', return_value=0):
                    text = ''.join(text for text, _ in panel.temps_text(gpu))
                self.assertIn('VR_GFX n/a', text)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    panel.plain({'gpus': [gpu], 'cpu_model': 'test', 'cpu_chips': [], 'fans': []})
                self.assertIn('VR_SOC n/a', out.getvalue())
                self.assertIn('blower 1400 RPM', out.getvalue())
                self.assertNotIn('511', out.getvalue())


if __name__ == '__main__':
    unittest.main()
