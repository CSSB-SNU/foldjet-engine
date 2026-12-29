import sys

sys.argv = [sys.argv[0], *sys.argv[1:]]
from exp import ext

for v in sys.argv[1:]: ext(v)
