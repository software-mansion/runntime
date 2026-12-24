#!/bin/sh
# usage: scripts/run.sh "<query>"   prints bench + check summary for one configuration
cd "$(dirname "$0")/.."
node scripts/browse.mjs "http://localhost:5301/bench.html?$1" __bench 2>&1 | grep -v "vite\]\|implicit-conversion\|u32$\|^\] to i32\|Consider using\|^\[console.warn\]" | python3 -c "
import sys,json
t=sys.stdin.read()
try: i=t.index('{'); d=json.loads(t[i:])
except Exception: print(t); sys.exit()
print({k:(round(v,2) if isinstance(v,float) else v) for k,v in d.items() if k in ('precision','medianMs','p90Ms','minMs','loadMs','dispatchesPerFrame','error')})
for k in (d.get('profile') or []): print('  ',round(k['ms'],3), k['count'], k['name'])"
node scripts/browse.mjs "http://localhost:5301/check.html?$1" __check 2>&1 | grep -v "vite\]" | python3 -c "
import sys,json
t=sys.stdin.read()
try: i=t.index('{'); d=json.loads(t[i:])
except Exception: print(t); sys.exit()
for k,v in d.items(): print('  ',k, json.dumps({a:(round(b,5) if isinstance(b,float) else b) for a,b in v.items()}) if isinstance(v,dict) else v)"
