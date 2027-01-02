w=$1; set -- $2
[ "$1" = exact ] || exec "$w/main" "$w" "$@"
shift; M5N_ROWS_EXACT=1 exec "$w/main" "$w" lanes "$@"
