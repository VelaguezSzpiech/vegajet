from pathlib import Path
s=Path('direct.hip').read_text()
s='''// SPDX-License-Identifier: AGPL-3.0-only
// One wave per output. Each lane loads a 16-byte weight once per K tile.
// Wider batches use cached activations to stay within the register budget.
'''+s
s=s.replace('constexpr unsigned count=8;\n for(unsigned p=0;p<count;p+=8){\n   unsigned n=(blockIdx.x-base)*count+p+wave;', 'unsigned n=(blockIdx.x-base)*8+wave;').replace(' }\n }\n#if UP',' }\n#if UP')
s=s.replace(' __shared__ uint4 X[M*64];',' #if !L1\n __shared__ uint4 X[M*64];').replace(' __shared__ float D[M*64];',' __shared__ float D[M*64];\n#endif')
s=s.replace('auto w=buf<uint4,AUX>','auto w=buf<uint4,3>').replace('buf<uint16_t,AUX>','buf<uint16_t,3>').replace('#if UP','// One complete 32-element quantization group per half wave.').removesuffix('#endif\n')
s=s.replace('   for(unsigned b=0;b<M;b+=4){','   for(unsigned b=0;b<M;b+=4){').replace('float v=z[0];','').replace('+n]=v;', '+n]=z[0];')
Path('release.hip').write_text(s)
