# Source from score.sh or handoff.sh. Keep the paired builds identical.
ahead_flags(){
 local v=$1 depth
 case ${v:4:1} in r) depth=2;; j) depth=3;; f) depth=4;; *) return 2;; esac
 flags=-DVJ_SL_AHEAD=$depth
 case ${v:5} in s) flags+=' -DVJ_SL_STRIPS';; l) flags+=' -DVJ_SL_SEPARATE';; la) flags+=' -DVJ_SL_SEPARATE -DVJ_SL_EARLY';; *) return 2;; esac
}
