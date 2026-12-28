set -eu
source env.sh
exec 9>tiny.lock
flock -n 9
exec env35/bin/python -Bu bstage.py
