import sys, re, random
random.seed(42)
N_PER_BAND = 20
bands = [(0,1600),(1600,2000),(2000,2400),(2400,4000)]
import zstandard
with open(sys.argv[1], "rb") as f:
    data = zstandard.ZstdDecompressor().stream_reader(f).read(400_000_000).decode("utf-8", "ignore")
games = re.split(r'\n\n(?=\[Event )', data)[:-1]
pool = {b: [] for b in bands}
for g in games:
    if '[%eval' not in g or len(re.findall(r'\d+\.', g)) < 15: continue
    w, b = re.search(r'WhiteElo "(\d+)"', g), re.search(r'BlackElo "(\d+)"', g)
    if not (w and b): continue
    avg = (int(w.group(1)) + int(b.group(1))) / 2
    for lo, hi in bands:
        if lo <= avg < hi: pool[(lo, hi)].append(g)
out = []
for band, gs in pool.items():
    k = min(N_PER_BAND, len(gs)); print(band, "available", len(gs), "taken", k)
    out += random.sample(gs, k)
open("games/01_sample.pgn", "w").write("\n\n".join(out) + "\n")