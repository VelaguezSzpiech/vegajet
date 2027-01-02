w=$1; set -- $2
[ "$1" = split ] || exec "$w/main" "$w" "$@"
shift; M5N_ROUTER_SPLIT=1 exec "$w/main" "$w" lanes "$@"
