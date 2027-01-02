import subprocess,sys
r=subprocess.run(sys.argv[1:]); print('rc',r.returncode)
