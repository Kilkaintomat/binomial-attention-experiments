set -eu
source env.sh
env35/bin/python -m pip install --target arrow --no-deps --only-binary=:all: pyarrow
env35/bin/python -Bu corpus.py
