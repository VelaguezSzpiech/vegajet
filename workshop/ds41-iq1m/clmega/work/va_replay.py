# va_replay.py ARENA_BYTES: address of every buffer reserved before the first copy, in the order of core/kfd_runtime.cpp (prepare_compute, prepare_aql_queue, create_sdma_queue; default modes)
import sys
M2=1<<21; cur=0x1000000000; arena=int(sys.argv[1]); out=[]
up=lambda x,a:(x+a-1)//a*a
def take(name,size,align):
    global cur
    va=up(cur,align); cur=va+size; out.append((va,size,name)); return va
for r in range(3): take(f'arena card {r}',arena,M2)
take('pinned staging 64 MiB',64<<20,4096); take('P2P payload',4*(16<<20),M2); take('P2P flags',4*16384,4096)
cwsr=20910080+20480+65536
for r in range(3):
    take(f'card {r} AQL ring',2048*64,M2); take(f'card {r} EOP',4096,4096); take(f'card {r} CWSR',up(cwsr,4096),M2)
    take(f'card {r} compute queue pointer page',4096,M2); take(f'card {r} kernarg pool',(2048+14336)*1024,M2)
take('SDMA card 0 ring',65536,M2); take('SDMA card 0 pointer page',4096,M2); take('SDMA card 0 fence page',4096,M2); take('SDMA card 0 bounce',4<<20,4096)
f=int(sys.argv[2],16) if len(sys.argv)>2 else None
for va,s,n in out: print(f'{va:#x} {s:>12} {n}'+('   <== FAULT PAGE' if f is not None and va<=f<up(va+s,4096) else ''))
