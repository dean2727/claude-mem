"""MiniLM CPU embedding process. No network calls, no generative model."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

model = Path(os.getenv("CLAUDE_MEM_MINILM_PATH", Path(sys.argv[1]).resolve().parent/"minilm"))
tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
tokenizer.enable_truncation(max_length=256)
tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
options = ort.SessionOptions()
options.intra_op_num_threads = 2
options.inter_op_num_threads = 1
options.add_session_config_entry("session.intra_op.allow_spinning", "0")
session = ort.InferenceSession(str(model/"model.onnx"), options, providers=["CPUExecutionProvider"])
cache = sqlite3.connect(sys.argv[1], timeout=30)
cache.execute("CREATE TABLE IF NOT EXISTS vectors (hash BLOB PRIMARY KEY, vector BLOB NOT NULL)")

def digest(text):
    return hashlib.sha256(text.encode()).digest()

def encode(texts):
    keys = [digest(t) for t in texts]
    vectors = {}
    for key in set(keys):
        row = cache.execute("SELECT vector FROM vectors WHERE hash=?", (key,)).fetchone()
        if row:
            vectors[key] = np.frombuffer(row[0], dtype="<f4")
    missing = {k:t for k,t in zip(keys,texts) if k not in vectors}
    ordered = sorted(missing, key=lambda k: len(missing[k]))
    for start in range(0,len(ordered),24):
        batch = ordered[start:start+24]
        tokens = tokenizer.encode_batch([missing[k] for k in batch])
        mask = np.array([t.attention_mask for t in tokens], dtype=np.int64)
        hidden = session.run(None, dict(input_ids=np.array([t.ids for t in tokens],dtype=np.int64),
                             attention_mask=mask, token_type_ids=np.zeros_like(mask)))[0]
        pooled = (hidden * mask[:,:,None]).sum(axis=1)
        pooled /= np.maximum(np.linalg.norm(pooled,axis=1,keepdims=True),1e-12)
        vectors.update(zip(batch,pooled.astype("<f4")))
    if missing:
        with cache:
            cache.executemany("INSERT OR IGNORE INTO vectors VALUES (?,?)",
                              [(k,vectors[k].tobytes()) for k in missing])
    return [vectors[k].tolist() for k in keys]

if __name__ == "__main__":
    for line in sys.stdin:
        try:
            print(json.dumps(encode(json.loads(line)),allow_nan=False),flush=True)
        except Exception as error:
            print(json.dumps({"error":type(error).__name__}),flush=True)
