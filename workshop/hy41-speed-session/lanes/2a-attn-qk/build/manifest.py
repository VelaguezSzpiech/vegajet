from pathlib import Path
import difflib
path='ops/kernels/hsaco_gates.txt'
stock=Path('source',path).read_text()
anchor='vj_hy41_rmp_k4 stream\n'
assert stock.count(anchor)==1
names=['vj_hy41_'+kind+'_k'+str(k) for kind in ('rmqi','rmpi_sp','rmpi_win') for k in range(2,5)]
augmented=stock.replace(anchor,anchor+'# Independent-slot Q/K and attention (vj_hy41_indep_attn.hip)\n'+''.join(n+' stream\n' for n in names))
Path('build/manifest.patch').write_text(''.join(difflib.unified_diff(stock.splitlines(True),augmented.splitlines(True),fromfile='a/'+path,tofile='b/'+path)))
Path('build',path).parent.mkdir(parents=True,exist_ok=True)
Path('build',path).write_text(augmented)
cmake=Path('source/CMakeLists.txt').read_text()
start=cmake.index('set(VJ_GATE_MANIFEST ')
end=cmake.index('\n',cmake.index('file(CONFIGURE OUTPUT "${CMAKE_BINARY_DIR}/generated/hsaco_gates.inc"',start))
Path('build/manifest.cmake').write_text('cmake_minimum_required(VERSION 3.20)\n'+cmake[start:end]+'\n')
