"""Compare every SQLite field ID with a Qdrant collection, without printing content."""
import json
from pathlib import Path
import sqlite3
import sys
from http.client import HTTPConnection, HTTPSConnection
import re
import time
from urllib.parse import urlsplit

root = Path.home()/".claude-mem"
config = json.loads(Path(sys.argv[1]).read_text())
endpoint = config["CLAUDE_MEM_QDRANT_URL"].rstrip("/")
url = urlsplit(endpoint)
if url.scheme != "https" and not (url.scheme == "http" and url.hostname in ("localhost","127.0.0.1","::1")):
    raise ValueError("HTTPS required for remote endpoints")
collection = config.get("CLAUDE_MEM_QDRANT_COLLECTION","cm__claude-mem")
if (not url.hostname or url.path or url.query or url.fragment or url.username or url.password
        or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*",collection)):
    raise ValueError("Invalid endpoint or collection")
conn = (HTTPSConnection if url.scheme == "https" else HTTPConnection)(url.hostname,url.port,timeout=60)
def scroll(payload):
    for attempt in range(5):
        try:
            conn.request("POST","/collections/"+collection+"/points/scroll",
                         body=json.dumps(payload),headers={"api-key":config["CLAUDE_MEM_QDRANT_API_KEY"],
                                                          "Content-Type":"application/json"})
            response = conn.getresponse()
            data = response.read()
            if response.status == 200:
                return json.loads(data)["result"]
            if response.status not in (429,502,503,504):
                raise RuntimeError(f"Qdrant scroll failed (HTTP {response.status})")
        except (ConnectionError,TimeoutError):
            conn.close()
        time.sleep(2**attempt)
    raise RuntimeError("Qdrant scroll retry limit exceeded")

db = sqlite3.connect((root/"claude-mem.db").as_uri()+"?mode=ro",uri=True)
db.execute("BEGIN")
expected = set()
for i, narrative, text, count in db.execute("SELECT id, narrative, text, json_array_length(facts) FROM observations"):
    if narrative: expected.add(f"obs_{i}_narrative")
    if text: expected.add(f"obs_{i}_text")
    expected.update(f"obs_{i}_fact_{j}" for j in range(count or 0))
fields = ["request","investigated","learned","completed","next_steps","notes"]
for i,*values in db.execute("SELECT id,"+",".join(fields)+" FROM session_summaries"):
    expected.update(f"summary_{i}_{name}" for name,value in zip(fields,values) if value)
expected.update(f"prompt_{i}" for i, in db.execute("SELECT id FROM user_prompts"))
db.close()
actual,archive=set(),set()
offset=None
while True:
    payload = dict(limit=1000, with_vector=False, with_payload=["document_id","archive_only"])
    if offset is not None: payload["offset"]=offset
    page=scroll(payload)
    for point in page["points"]:
        meta=point["payload"]
        ids = archive if meta.get("archive_only") else actual
        if meta["document_id"] in ids: raise RuntimeError("Duplicate field ID")
        ids.add(meta["document_id"])
    offset=page.get("next_page_offset")
    if offset is None: break
conn.close()
print(dict(expected=len(expected),indexed=len(actual),missing=len(expected-actual),
           extra=len(actual-expected),archived=len(archive),total=len(archive)+len(actual)))
if expected-actual: sys.exit(1)
if len(sys.argv)>2:
    source = sqlite3.connect(Path(sys.argv[2]).resolve().as_uri()+"?mode=ro",uri=True)
    ids = {i for i, in source.execute("SELECT id FROM docs")}
    print(dict(chroma_fields=len(ids),missing_from_qdrant=len(ids-(actual|archive))))
    if ids-(actual|archive): sys.exit(1)
