#!/usr/bin/env bash
# Show why a container or its test failed as annotations of the GitHub Actions run, which can be read
# without opening the logs. Usage: explain_failure.sh FILE...
set -u
compose=(docker compose -p demandiq-test)

annotate() {  # Title, with the text on standard input. Line breaks and % have to be encoded.
  local text
  text=$(tail -n 40 | tail -c 3500 | sed -e 's/%/%25/g' -e 's/\r//g' | awk '{printf "%s%%0A", $0}')
  echo "::error title=$1::${text:-no output}"
}

for file in "$@"; do
  if [ -f "$file" ]; then annotate "$file" < "$file"; fi
done
"${compose[@]}" ps --all --format '{{.Service}}: {{.Status}}' 2>&1 | annotate "Containers"
for service in database api dashboard; do
  "${compose[@]}" logs --no-color --no-log-prefix --tail 40 "$service" 2>&1 | annotate "Log of $service"
done
