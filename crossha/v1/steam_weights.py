"""Fetch a pinned public OpenHA fallback with resumable verified shard transfers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
from huggingface_hub.hf_api import RepoFile
import requests


REPO="CraftJarvis/minecraft-openha-qwen2vl-7b-2509"
REVISION="e27c299fdc9b8e20a489633873c45dd8467c6063"
CHUNK=32*1024*1024


def sha256(path):
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_payload(member,destination,endpoint,*,repo,revision,repo_type=None):
    target=destination/member.path
    size=member.size
    digest=member.lfs.sha256
    if target.is_file():
        if target.stat().st_size==size and sha256(target)==digest:
            return
        raise ValueError(f"Existing checkpoint shard does not match its published digest: {target}")
    partial=target.with_suffix(target.suffix+".partial")
    if not partial.exists():
        prior=list((destination/".cache/huggingface/download").glob(f"*.{digest}.incomplete"))
        if len(prior)==1 and 0<prior[0].stat().st_size<=size:
            prior[0].replace(partial)
    current=partial.stat().st_size if partial.is_file() else 0
    if current>size:
        raise ValueError(f"Oversize partial shard {partial}")
    url=hf_hub_url(repo,member.path,revision=revision,repo_type=repo_type,endpoint=endpoint)
    with requests.Session() as session, partial.open("ab") as output:
        while current<size:
            end=min(current+CHUNK,size)-1
            for attempt in range(5):
                try:
                    with session.get(url,headers={"Range":f"bytes={current}-{end}","Accept-Encoding":"identity"},
                                     stream=True,timeout=(15,45)) as response:
                        expected=f"bytes {current}-{end}/{size}"
                        if response.status_code!=206 or response.headers.get("Content-Range")!=expected:
                            raise OSError(f"Unexpected range response {response.status_code}: {response.headers.get('Content-Range')}")
                        data=response.content
                    if len(data)!=end-current+1:
                        raise OSError(f"Truncated checkpoint range for {member.path}")
                except (OSError,requests.RequestException):
                    if attempt==4:
                        raise
                    time.sleep(2**attempt)
                else:
                    break
            output.write(data)
            output.flush()
            current=end+1
            if current==size or current//(256*1024*1024)!=(current-len(data))//(256*1024*1024):
                print(f"{target.name}: {current}/{size}",flush=True)
    if sha256(partial)!=digest:
        raise ValueError(f"Published SHA-256 mismatch: {partial}")
    partial.replace(target)


def fetch_all(out, workers):
    api=HfApi()
    members=[f for f in api.list_repo_tree(REPO,revision=REVISION) if isinstance(f,RepoFile)]
    payloads=[f for f in members if f.path.endswith(".safetensors")]
    if not payloads or any(f.lfs is None for f in payloads):
        raise ValueError("The pinned repository does not expose model shard hashes")
    out.mkdir(parents=True,exist_ok=True)
    for f in members:
        if f.path.endswith((".json",".txt",".model",".jinja")):
            hf_hub_download(REPO,f.path,revision=REVISION,local_dir=out,endpoint=api.endpoint,token=False)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda f:fetch_payload(f,out,api.endpoint,repo=REPO,revision=REVISION),payloads))
    marker=out/"source.json"
    temp=marker.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(repo=REPO,revision=REVISION,shards={f.path:f.lfs.sha256 for f in payloads}),indent=2))
    temp.replace(marker)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    fetch_all(args.out,args.workers)


if __name__=="__main__":
    main()
