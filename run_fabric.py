"""Run the 5 lenses on fabric-of.json inter-message time deltas.
This treats the conversation as a signal: each message happens at some time,
and the gap between successive messages is the sample."""
import json, numpy as np
from datetime import datetime
from lenses import LENSES, p_against_shuffles

print("Loading fabric-of.json ...")
with open('/Users/space/Downloads/fabric-of.json') as f:
    d = json.load(f)
print(f"  {len(d)} messages")

def parse_ts(s):
    # "2026-12-02 01:32:08" -> seconds since epoch
    return datetime.fromisoformat(str(s).replace(' ', 'T')).timestamp()

ts = []
for m in d:
    t = m.get('created_at')
    if t is None:
        continue
    try:
        ts.append(parse_ts(t))
    except Exception:
        continue
ts = np.array(sorted(ts))
dts = np.diff(ts)
# Drop zeros and absurd gaps (overnight pauses) to focus on active-session rhythm
# Keep deltas in [1 sec, 2 hours]
keep = (dts >= 1) & (dts <= 7200)
dts_clean = dts[keep]
# Work in log-seconds since human message pacing is log-scale
x = np.log10(dts_clean)
print(f"  {len(dts)} raw deltas, {len(dts_clean)} after filter ([1s, 2h])")
print(f"  log10 Δt: mean={x.mean():.2f}, std={x.std():.2f}, min={x.min():.2f}, max={x.max():.2f}")
print()

print("=" * 70)
print(f"{'lens':<22}  {'value':>10}  {'p vs 19 shuffles':>18}")
print("-" * 70)
for name in LENSES:
    v, p = p_against_shuffles(x, name)
    marker = '*' if (not np.isnan(p) and p <= 0.05) else ' '
    print(f"{name:<22}  {v:>10.4f}  {p:>18.3f}  {marker}")
print("-" * 70)
print("* = reached smallest possible p (1/20 = 0.050), i.e. the real value is")
print("    an extremum against all 19 shuffles on that lens.")
