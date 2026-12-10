#!/bin/bash
# While a coarse build runs, prune attempt-k once attempt-(k+2) exists (k+1 already copied k); at the end keep only the last attempt.
B="$1"; EXIT="$2"
pruned=" "
while true; do
  done_flag=0; test -e "$EXIT" && done_flag=1
  last=$(ls -d "$B"/attempt-* 2>/dev/null | sed "s/.*attempt-//" | sort -n | tail -1)
  for k in $(ls -d "$B"/attempt-* 2>/dev/null | sed "s/.*attempt-//" | sort -n); do
    keep=$((last - 1)); [ $done_flag = 1 ] && keep=$last
    if [ "$k" -lt "$keep" ] && [[ "$pruned" != *" $k "* ]]; then
      "$(dirname "$0")"/prune_attempt.sh "$B/attempt-$k" && pruned="$pruned$k "
    fi
  done
  [ $done_flag = 1 ] && break
  sleep 60
done
echo "pruned:$pruned last:$last"
