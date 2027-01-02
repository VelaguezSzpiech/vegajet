"""Write conditional HY41 decode scenarios to stdout. No device access."""
import csv
import sys

out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(["case","active","reference_single_tps","aggregate_low","aggregate_high","each_low","each_high"])
def emit(case,n,base,a,b):
    out.writerow([case,n,base,*[round(x,1) for x in (a,b,a/n,b/n)]])

for case,base in [('short CSV',159.5),('8K',162.7),('64K',142.8),('200K',137.1),
                  ('262K interpolated first',137.1-25.6*(262144-196012)/(980144-196012)),
                  ('512K interpolated first',137.1-25.6*(524288-196012)/(980144-196012)),
                  ('258K stock recall only',157.4),('980K first',111.5),('980K followup',96.3),
                  ('8K repetitive only',240.2)]:
    emit(case,1,base,base/.95,base*1.06/.88)

# Each scenario uses two target rows per active slot.
for case,m2,m4,n,remote in [('64K',12.665,18.118,2,False),('64K',12.665,18.118,4,False),
                          ('262K proxy',13.313,19.309,2,False),('262K striped proxy',13.313,19.309,4,True),
                          ('1M striped proxy',15.487,23.814,2,True)]:
    verify=m4+(n-2)*(m4-m2)
    peer=2*n*9.28/8192*1000 if remote else 0
    low=1000*n*1.55/(verify*.95+5+peer)
    high=1000*n*1.80/(verify*.88+3+peer*.25)
    emit(case,n,'',low,high)
