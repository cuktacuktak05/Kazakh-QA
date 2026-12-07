"""Download pinned public Arctic weights without the hanging Hub file lock."""
import hashlib
import json
import time
import urllib.request

from common import RUN

MODEL = "Snowflake/snowflake-arctic-embed-l-v2.0"
REVISION = "ac6544c8a46e00af67e330e85a9028c66b8cfd9a"
RUN.mkdir(parents=True, exist_ok=True)
metadata_path = RUN / "arctic_hub_metadata.json"
if metadata_path.exists():
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
else:
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{MODEL}/revision/{REVISION}?blobs=true", timeout=30) as response:
        metadata = json.load(response)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
if metadata["sha"] != REVISION:
    raise ValueError("Arctic revision differs from the pinned experiment revision")
target = RUN / "models/arctic"
target.mkdir(parents=True, exist_ok=True)
files = ["config.json", "config_sentence_transformers.json", "modules.json",
         "1_Pooling/config.json", "sentencepiece.bpe.model", "special_tokens_map.json",
         "tokenizer.json", "tokenizer_config.json", "model.safetensors"]
receipts = {}
for name in files:
    path = target / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
        part = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as stream:
            expected = int(response.headers.get("Content-Length", "0"))
            done = 0
            last = time.monotonic()
            while block := response.read(4 * 1024 * 1024):
                stream.write(block)
                done += len(block)
                if time.monotonic() - last > 15:
                    print(f"{name}: {done / 2**20:.0f} / {expected / 2**20:.0f} MiB", flush=True)
                    last = time.monotonic()
        if expected and part.stat().st_size != expected:
            raise RuntimeError(f"Incomplete download: {name}")
        part.replace(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(4 * 1024 * 1024):
            digest.update(block)
    receipts[name] = {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}
    entry = next(x for x in metadata["siblings"] if x["rfilename"] == name)
    expected_hash = entry.get("lfs", {}).get("sha256")
    if expected_hash and digest.hexdigest() != expected_hash:
        raise ValueError(f"Downloaded file hash mismatch: {name}")
    print(f"Downloaded {name}: {path.stat().st_size} bytes", flush=True)
(RUN / "arctic_download_receipt.json").write_text(
    json.dumps({"model": metadata['id'], "revision": metadata['sha'], "files": receipts}, indent=2), encoding="utf-8")
