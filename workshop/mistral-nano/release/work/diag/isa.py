import re,subprocess
for mod in ['gemv_m8','gemv_m','r20_3','r20_6','once10','once20']:
 s=subprocess.check_output(['/srv/dev/opt/therock-7.12/lib/llvm/bin/llvm-objdump','--mcpu=gfx906','-d','long20_vj_m5n_'+mod+'.co'],text=True)
 pairs=re.split(r'^[0-9a-f]+ <(vj_[^>]+)>:',s,flags=re.M)
 for k,l in zip(pairs[1::2],pairs[2::2]):
    if re.search('fast_m[248]$|idx_score|radix_slab|once',k): print(k,l.count('v_mul_lo_u32'),l.count('flat_load'),len(re.findall(r'\bslc\b',l)),l.count('buffer_load_dwordx4'))
