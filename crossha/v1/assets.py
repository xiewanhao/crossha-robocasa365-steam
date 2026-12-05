"""Provision the exact RoboCasa asset members referenced by downloaded demonstrations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import gzip
import io
import json
import os
from pathlib import Path
from posixpath import normpath
from tempfile import NamedTemporaryFile
import urllib.request
import xml.etree.ElementTree as ET
from zipfile import ZipFile
from huggingface_hub import HfApi, hf_hub_url

ARCHIVES=(
    ("fixtures","IIFAN/robocasa365-lightwheel-fixtures","fixtures_lightwheel.zip"),
    ("fixtures","robocasa/robocasa-assets","fixtures.zip"),
    ("textures","robocasa/robocasa-assets","textures.zip"),
    ("generative_textures","robocasa/robocasa-assets","generative_textures.zip"),
    ("objects/objaverse","robocasa/robocasa-assets","objaverse.zip"),
    ("objects/aigen_objs","robocasa/robocasa-assets","aigen_objs.zip"),
    ("objects/lightwheel","IIFAN/robocasa365-lightwheel-objects","objects_lightwheel.zip"),
)
REVISIONS={
    "robocasa/robocasa-assets":"1b92c3d02ca4354984fec961357db0bff7b32166",
    "IIFAN/robocasa365-lightwheel-fixtures":"0cf51d45ab07fce13c4733ee1fe20bb01399768c",
    "IIFAN/robocasa365-lightwheel-objects":"3f7f7aee8ef4367dfdc85a86778467cf8527f8fb",
}
BLOCK=2*1024*1024


class RangeFile(io.RawIOBase):
    def __init__(self,url,size):
        self.url,self.size=url,size
        self.offset=0
        self.start,self.data=-1,b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self,offset,whence=io.SEEK_SET):
        base={io.SEEK_SET:0,io.SEEK_CUR:self.offset,io.SEEK_END:self.size}[whence]
        pos=base+offset
        if pos<0:
            raise OSError("Negative archive seek")
        self.offset=pos
        return pos

    def read(self,length=-1):
        end=self.size if length<0 else min(self.offset+length,self.size)
        chunks=[]
        while self.offset<end:
            if not self.start<=self.offset<self.start+len(self.data):
                start=self.offset//BLOCK*BLOCK
                stop=min(start+BLOCK-1,self.size-1)
                request=urllib.request.Request(self.url,headers={"Range":f"bytes={start}-{stop}"})
                for attempt in range(4):
                    try:
                        with urllib.request.urlopen(request,timeout=90) as response:
                            if response.status!=206 or response.headers.get("Content-Range")!=f"bytes {start}-{stop}/{self.size}":
                                raise OSError(f"Archive server did not honor byte range: {self.url}")
                            data=response.read()
                        if len(data)!=stop-start+1:
                            raise OSError(f"Truncated archive range: {self.url}")
                        break
                    except OSError:
                        if attempt==3:
                            raise
                self.start,self.data=start,data
            final=min(end,self.start+len(self.data))
            chunks.append(self.data[self.offset-self.start:final-self.start])
            self.offset=final
        return b"".join(chunks)


def asset_member(name):
    prefix="/robocasa/models/assets/"
    if prefix not in name:
        return None
    item=Path(normpath(name.split(prefix,1)[1]))
    if item.is_absolute() or ".." in item.parts:
        raise ValueError(f"Unsafe asset path {item}")
    return item.as_posix()


def source_members(root, *, native=False):
    needed=set()
    for xml in root.rglob("model.xml.gz"):
        with gzip.open(xml,"rt") as stream:
            spec=ET.parse(stream).getroot()
        for e in spec.findall(".//*[@file]"):
            name=asset_member(e.attrib["file"])
            if name is not None:
                needed.add(name)
        if native:
            meta=json.loads((xml.parent/"ep_meta.json").read_text())
            for obj in meta.get("object_cfgs",[]):
                name=asset_member(obj.get("info",{}).get("mjcf_path",""))
                if name is not None:
                    needed.add(name)
    return needed


def member_index(z):
    index={}
    for meta in z.infolist():
        if meta.is_dir():
            continue
        parts=meta.filename.split("/")
        for i in range(min(4,len(parts))):
            key="/".join(parts[i:])
            if key not in index:
                index[key]=meta
            elif index[key]!=meta:
                index[key]=None
    return index


def matches(index,member):
    for candidate in (member, member.split("/",1)[-1], member.split("/",2)[-1]):
        if (entry:=index.get(candidate)) is not None:
            return entry
    return None


def provision_group(remaining,out,archives,fixture_zip):
    api=HfApi()
    remain=set(remaining)
    for group,repo,filename in archives:
        names=remain.copy()
        if not names:
            continue
        with ExitStack() as stack:
            if filename=="fixtures_lightwheel.zip" and fixture_zip is not None:
                z=stack.enter_context(ZipFile(fixture_zip))
            else:
                branch=REVISIONS[repo]
                files=api.get_paths_info(repo,[filename],repo_type="dataset",revision=branch)
                if len(files)!=1:
                    raise FileNotFoundError(f"{filename} missing in {repo}@{branch}")
                info=files[0]
                url=hf_hub_url(repo,filename,repo_type="dataset",revision=branch)
                z=stack.enter_context(ZipFile(RangeFile(url,info.size)))
            index=member_index(z)
            entries=[(p,matches(index,p)) for p in names]
            for name,item in sorted((p for p in entries if p[1] is not None),key=lambda x:x[1].header_offset):
                path=out/name
                path.parent.mkdir(parents=True,exist_ok=True)
                tmp=path.with_suffix(path.suffix+".tmp")
                tmp.write_bytes(z.read(item))
                tmp.replace(path)
                remain.discard(name)
        print(group,len(names)-len(names&remain),"/",len(names),flush=True)
    return remain


def provision(raw,out,fixture_zip=None,workers=1,*,native=False):
    needed=source_members(raw,native=native)
    if not needed:
        raise ValueError(f"No demo assets listed under {raw}")
    remain={p for p in needed if not (out/p).is_file()}
    groups={}
    for archive in ARCHIVES:
        groups.setdefault(archive[0],[]).append(archive)
    tasks=[({p for p in remain if p.startswith(group+"/")},archives) for group,archives in groups.items()]
    covered=set().union(*(members for members,_ in tasks))
    with ThreadPoolExecutor(workers) as executor:
        pending=[executor.submit(provision_group,members,out,archives,fixture_zip)
                 for members,archives in tasks if members]
        remain=(remain-covered).union(*(job.result() for job in pending))
    if remain:
        raise FileNotFoundError(f"{len(remain)} assets missing from checked archives: {sorted(remain)[:10]}")
    print("Verified",len(needed),"RoboCasa asset files",flush=True)


def native_archive_path(group, name):
    member=Path(name)
    if member.is_absolute() or ".." in member.parts:
        raise ValueError(f"Unsafe asset path {name}")
    if member.as_posix() in {"README.md","LICENSE","LICENSE.md",".gitattributes",".DS_Store"} or member.parts[:1]==("__MACOSX",):
        return None
    prefix=Path(group)
    if member.is_relative_to(prefix):
        return member
    if len(prefix.parts)==2 and member.parts[0]==prefix.parts[-1]:
        return Path(prefix.parts[0])/member
    raise ValueError(f"Unexpected archive path for {group}: {name}")


def native_archive_members(archive,group):
    for member in archive.infolist():
        if not member.is_dir():
            path=native_archive_path(group,member.filename)
            if path is not None:
                yield path,member


def install_archive(group,repo,archive,assets,cache,fixture_zip):
    if fixture_zip is not None and archive=="fixtures_lightwheel.zip":
        local=fixture_zip
    else:
        from .steam_weights import fetch_payload

        api=HfApi()
        revision=REVISIONS[repo]
        entry,=api.get_paths_info(repo,[archive],repo_type="dataset",revision=revision)
        local=cache/archive
        if not local.is_file():
            url=hf_hub_url(repo,archive,repo_type="dataset",revision=revision,endpoint=api.endpoint)
            with ZipFile(RangeFile(url,entry.size)) as z:
                if all((assets/path).is_file() for path,_ in native_archive_members(z,group)):
                    print(f"Already installed: {archive}",flush=True)
                    return
        fetch_payload(entry,cache,api.endpoint,repo=repo,revision=revision,repo_type="dataset")
    installed=0
    with ZipFile(local) as z:
        for path,member in native_archive_members(z,group):
            target=assets/path
            if target.is_file():
                continue
            target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(member) as source, NamedTemporaryFile(dir=target.parent,delete=False) as stream:
                temp=Path(stream.name)
                try:
                    for block in iter(lambda:source.read(1024*1024),b""):
                        stream.write(block)
                    stream.flush()
                    os.link(temp,target)
                    installed+=1
                except FileExistsError:
                    pass
                finally:
                    temp.unlink()
    print(f"Installed {installed} missing files from {archive}",flush=True)


def install_native(assets,cache,fixture_zip,workers):
    cache.mkdir(parents=True,exist_ok=True)
    groups={}
    for group,repo,archive in ARCHIVES:
        if group!="objects/aigen_objs":
            groups.setdefault(group,[]).append((group,repo,archive))

    def install_group(group):
        for root,repo,archive in group:
            install_archive(root,repo,archive,assets,cache,fixture_zip)

    with ThreadPoolExecutor(workers) as executor:
        list(executor.map(install_group,groups.values()))
    print("Native kitchen archives installed",flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--fixture-zip",type=Path)
    cli.add_argument("--workers",type=int,default=1)
    cli.add_argument("--native",action="store_true",help="Also retrieve object definitions used by native episode reset")
    cli.add_argument("--install-native",action="store_true",help="Install the complete default RoboCasa kitchen asset catalog")
    cli.add_argument("--archive-cache",type=Path,help="Cache for verified complete native archives")
    args=cli.parse_args()
    if args.workers<1:
        cli.error("workers must be positive")
    if args.install_native:
        if args.archive_cache is None:
            cli.error("--install-native requires --archive-cache")
        install_native(args.out,args.archive_cache,args.fixture_zip,args.workers)
    else:
        if args.raw is None:
            cli.error("supply --raw for demonstration asset extraction")
        provision(args.raw,args.out,args.fixture_zip,args.workers,native=args.native)

if __name__=="__main__":main()
