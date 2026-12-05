"""Fetch the pinned public perception checkpoints used by V1."""
import argparse
import hashlib
from pathlib import Path
import shutil

CAPNET="4ca8825ab393a4622b43286936a7f461bd02c0fa5780c19da03f3492155bfe8e"
SAM="2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318"


def provision(path):
    path.mkdir(parents=True,exist_ok=True)
    for file,sha in (("ckpt.pth",CAPNET),("sam2.1_hiera_large.pt",SAM)):
        dest=path/file
        if dest.exists():
            continue
        temp=dest.with_suffix(".download")
        if file=="ckpt.pth":
            import gdown
            result=gdown.download(id="1RFmB44T-z-8dt-unMojsPOmhm16ddUr3",output=str(temp),resume=True)
            if result is None:
                raise RuntimeError("CAP-Net download failed; provide the author's ckpt.pth")
        else:
            from huggingface_hub import hf_hub_download
            source=hf_hub_download("facebook/sam2.1-hiera-large",file)
            shutil.copyfile(source,temp)
        with temp.open("rb") as stream:
            observed=hashlib.file_digest(stream,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else sha256(stream)
        if observed!=sha:
            raise ValueError(f"Published weight checksum mismatch: {temp}")
        temp.replace(dest)


def sha256(stream):
    obj=hashlib.sha256()
    for block in iter(lambda:stream.read(1024*1024),b""):
        obj.update(block)
    return obj.hexdigest()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    provision(cli.parse_args().out)

if __name__=="__main__":main()
