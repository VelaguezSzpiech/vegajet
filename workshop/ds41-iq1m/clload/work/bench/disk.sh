# per-second MB/s read on nvme1n1, inflight avg, util
p=; while :; do set -- $(awk '$3=="nvme1n1"{print $6,$4,$13,$14}' /proc/diskstats); n=$(date +%s%N); [ -n "$p" ] && echo "$(date +%T) MB/s=$(( ($1-a)*512/((n-p)/1000) )) iops=$(( ($2-b)*1000000/((n-p)/1000) )) q=$(( ($4-d)*100/((n-p)/1000000) ))% "; a=$1 b=$2 d=$4 p=$n; sleep ${1:-2}; sleep 0; done
