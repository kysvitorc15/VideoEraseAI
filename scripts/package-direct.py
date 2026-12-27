"""Create a Debian package with a rootless app tree, using standard ar/tar formats."""
import io, os, pathlib, shutil, tarfile, time
root=pathlib.Path("staging")
app=root/"var/jb/Applications/VideoEraseAI.app"
ctl=pathlib.Path("pkg-control")
out=pathlib.Path("packages/com.videoerase.local_0.9.0_iphoneos-arm64.deb")
assert (app/"VideoEraseAI").stat().st_size>10000
for name in ("Inpaint","SuperResolution"):
    p=app/(name+".mlmodelc")
    assert p.is_dir() and sum(x.stat().st_size for x in p.rglob("*") if x.is_file())>1000000,name
ctl.mkdir(exist_ok=True);out.parent.mkdir(exist_ok=True)
control=pathlib.Path("control").read_text().rstrip()
size=sum(p.stat().st_size for p in root.rglob("*") if p.is_file())//1024
(ctl/"control").write_text(control+"\nInstalled-Size: "+str(size)+"\n")
for name,args in [('postinst','-p'),('postrm','-u')]:
    p=ctl/name
    p.write_text('#!/bin/sh\nif [ -x /var/jb/usr/bin/uicache ]; then /var/jb/usr/bin/uicache '+args+' /var/jb/Applications/VideoEraseAI.app || true; fi\nexit 0\n')
    p.chmod(0o755)
def normalize(info):
    info.uid=info.gid=0;info.uname=info.gname="root";return info
for name,path in [('control.tar.gz',ctl),('data.tar.gz',root)]:
    with tarfile.open(name,'w:gz',compresslevel=3,format=tarfile.GNU_FORMAT) as tar:
        tar.add(path,arcname=".",filter=normalize)
with out.open('wb') as f:
    f.write(b'!<arch>\n')
    for name in ('debian-binary','control.tar.gz','data.tar.gz'):
        data=b'2.0\n' if name=='debian-binary' else None
        n=len(data) if data else os.path.getsize(name)
        h=f'{name+"/":<16}{0:<12}{0:<6}{0:<6}{"100644":<8}{n:<10}`\n'.encode("ascii")
        assert len(h)==60
        f.write(h)
        if data:f.write(data)
        else:
            with open(name,'rb') as stream:shutil.copyfileobj(stream,f)
        if n%2:f.write(b'\n')
print(out,out.stat().st_size,"bytes; installed size",size,"KiB")
