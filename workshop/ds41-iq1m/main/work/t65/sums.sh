(cd /srv/dev/projects/ds41-iq1m/main/work/t65/k; for f in *.hsaco; do echo "$(sha256sum <$f | cut -d" " -f1) $(stat -c%s $f) $f"; done > SHA256SUMS)
