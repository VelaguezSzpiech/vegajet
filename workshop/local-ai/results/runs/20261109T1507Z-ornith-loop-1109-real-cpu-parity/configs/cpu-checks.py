import subprocess
models=[
'$MNT/d/LocalAI/models/ornith122b-iq3xxs-b/Ornith-1.5-122B-IQ3_XXS-B-00001-of-00002.gguf',
'$HOME/LocalAI-models/ornith122b-ad-iq3xxs-iq2s/Ornith-1.5-122B-AD-IQ3_XXS-IQ2_S.gguf',
'$MNT/d/LocalAI/models/ornith122b-ad-iq2s-iq2xs/Ornith-1.5-122B-AD-IQ2_S-IQ2_XS.gguf']
for model in models:
 print('MODEL:',model,flush=True)
 subprocess.run(['run/ornith-cpu-expert-check',model,'0','48'],check=True)
