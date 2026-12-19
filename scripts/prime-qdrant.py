"""Seed the local embedding cache using an archived Chroma collection and SQLite."""
from pathlib import Path
import runpy
import sqlite3
import sys

directory = Path(sys.argv[1])
directory.mkdir(mode=0o700, parents=True, exist_ok=True)
sys.argv[1] = str(directory/"minilm-v1.sqlite")
embed = runpy.run_path(str(Path(__file__).resolve().parents[1]/"plugin/scripts/qdrant-embed.py"))
cache, digest = embed["cache"], embed["digest"]
archive = sqlite3.connect(Path(sys.argv[2]).resolve().as_uri()+"?mode=ro", uri=True)
db = sqlite3.connect(Path(sys.argv[3]).resolve().as_uri()+"?mode=ro&immutable=1", uri=True)
with cache:
    cache.executemany("INSERT OR IGNORE INTO vectors VALUES (?,?)",
        ((digest(t),v) for t,v in archive.execute("select document,vector from docs where length(vector)=1536 and document is not null")))
print("Cached",cache.execute("select count(*) from vectors").fetchone()[0],flush=True)
sql = ["select narrative from observations","select text from observations","select value from observations, json_each(facts)",
       "select prompt_text from user_prompts"] + ["select "+key+" from session_summaries" for key in ("request","investigated","learned","completed","next_steps","notes")]
keys = {row[0] for row in cache.execute("select hash from vectors")}
missing = sorted({t for t, in db.execute(" UNION ALL ".join(sql)) if t and digest(t) not in keys},key=len)
print("New texts",len(missing),flush=True)
for i in range(0,len(missing),200):
    embed["encode"](missing[i:i+200])
    if i%2000==0: print(i,flush=True)
print("Cache ready",flush=True)
