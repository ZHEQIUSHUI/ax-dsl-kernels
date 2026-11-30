#!/usr/bin/env python3
"""Tiny read-only NFSv3 export for board testing (no root, high ports).

Serves one directory to the board so a 15 GiB GGUF never has to be copied onto
the board's full root filesystem.  Only the procedures mmap-less reads and
mount need are implemented.
"""
from __future__ import annotations

import argparse
import os
import socket
import socketserver
import stat
import struct
import threading
import time

NFS_PROG, NFS_VERS = 100003, 3
MOUNT_PROG, MOUNT_VERS = 100005, 3
ROOT = "/"
CHUNK = 1 << 20


def u32(v): return struct.pack(">I", v & 0xFFFFFFFF)
def u64(v): return struct.pack(">Q", v & 0xFFFFFFFFFFFFFFFF)
def i32(v): return struct.pack(">i", v)


class R:
    def __init__(self, b): self.b, self.o = b, 0
    def take(self, n):
        v = self.b[self.o:self.o + n]; self.o += n
        if len(v) != n: raise EOFError
        return v
    def u32(self): return struct.unpack(">I", self.take(4))[0]
    def u64(self): return struct.unpack(">Q", self.take(8))[0]
    def i32(self): return struct.unpack(">i", self.take(4))[0]
    def opaque(self): return self.take(self.u32())
    def string(self): return self.opaque().decode("utf-8", "surrogateescape")


def pad4(b): return b + b"\0" * ((4 - len(b) % 4) % 4)
def xstr(s):
    b = s.encode() if isinstance(s, str) else s
    return u32(len(b)) + pad4(b)


def fh_path(fh: bytes) -> str | None:
    try: p = fh.decode("utf-8", "surrogateescape")
    except Exception: return None
    if not p.startswith("/"): return None
    n = os.path.normpath(p)
    if n == "/": return ""
    if n.startswith("/..") or "/../" in n: return None
    return n.lstrip("/")


def path_fh(rel: str) -> bytes:
    return ("/" + rel).encode("utf-8", "surrogateescape")


class Nfs:
    def __init__(self, root):
        self.root = os.path.realpath(root)
        self.lock = threading.Lock()

    def real(self, rel):
        p = os.path.realpath(os.path.join(self.root, rel))
        if p != self.root and not p.startswith(self.root + os.sep):
            raise PermissionError
        return p

    def attr(self, rel):
        p = self.real(rel)
        s = os.stat(p)
        isdir = stat.S_ISDIR(s.st_mode)
        mode = (0o040755 if isdir else 0o100444)
        fid = s.st_ino & 0xFFFFFFFFFFFFFFFF
        return (1 if isdir else 2, mode, 2 if isdir else 1, s.st_uid, s.st_gid, s.st_size,
                (s.st_size + 511) // 512 * 512, 0, 0, fid, fid, int(s.st_atime), 0,
                int(s.st_mtime), 0, int(s.st_ctime), 0)

    @staticmethod
    def fattr(a):
        return b"".join((u32(a[0]), u32(a[1]), u32(a[2]), u32(a[3]), u32(a[4]), u64(a[5]),
                         u64(a[6]), u32(a[7]), u32(a[8]), u64(a[9]), u64(a[10]),
                         u32(a[11]), u32(a[12]), u32(a[13]), u32(a[14]), u32(a[15]), u32(a[16])))

    def handle(self, prog, proc, body):
        r = R(body)
        if prog == MOUNT_PROG:
            if proc == 0:
                return b""
            if proc == 1:  # MNT
                r.string()
                return u32(0) + xstr(path_fh("")) + u32(1) + u32(1)  # AUTH_SYS
            if proc == 3:  # UMNT
                r.string(); return b""
            if proc == 5:  # EXPORT
                return u32(1) + xstr("/") + u32(1) + xstr("*") + u32(0)
            return None

        if proc == 0:
            return b""
        if proc == 1:  # GETATTR
            fh = r.opaque()
            try: return u32(0) + self.fattr(self.attr(fh_path(fh)))
            except Exception: return u32(2)
        if proc == 3:  # LOOKUP
            fh, name = r.opaque(), r.string()
            base = fh_path(fh)
            if base is None: return u32(2)
            rel = os.path.normpath(os.path.join(base, name)).lstrip("/")
            try:
                a = self.attr(rel)
                return u32(0) + xstr(path_fh(rel)) + self.fattr(a)
            except Exception:
                return u32(2)
        if proc == 4:  # ACCESS
            fh, mask = r.opaque(), r.u32()
            try:
                self.attr(fh_path(fh))
                return u32(0) + self.fattr(self.attr(fh_path(fh))) + u32(mask & 0x3F)
            except Exception:
                return u32(2)
        if proc == 6:  # READ
            fh, off, count = r.opaque(), r.u64(), r.u32()
            try:
                p = self.real(fh_path(fh))
                with open(p, "rb") as f:
                    f.seek(off)
                    data = f.read(min(count, 4 * CHUNK))
                eof = off + len(data) >= os.stat(p).st_size
                return u32(0) + self.fattr(self.attr(fh_path(fh))) + u32(1 if eof else 0) + xstr(data)
            except Exception:
                return u32(2)
        if proc == 7:  # WRITE (read only)
            fh, off, count, stable = r.opaque(), r.u64(), r.u32(), r.u32()
            r.take(count)
            return u32(13)  # NFS3ERR_ROFS
        if proc == 16:  # READDIR
            fh, cookie, verf, count = r.opaque(), r.u64(), r.take(8), r.u32()
            try:
                rel = fh_path(fh); p = self.real(rel)
                names = [(fid, n) for fid, n in [(os.stat(os.path.join(p, n)).st_ino, n)
                                                 for n in os.listdir(p)]]
                names.sort(key=lambda x: (x[0], x[1]))
                start = 0 if cookie == 0 else next((i + 1 for i, (fid, _) in enumerate(names) if fid == cookie), len(names))
                out = u32(0) + verf + u32(1 if cookie == 0 else 0)
                for fid, n in names[start:]:
                    out += u32(1) + u64(fid) + xstr(n) + u64(fid)
                out += u32(0)
                return out
            except Exception:
                return u32(2)
        if proc == 18:  # FSSTAT
            fh = r.opaque(); a = self.attr(fh_path(fh)); s = os.statvfs(self.root)
            return (u32(0) + self.fattr(a) + u64(s.f_blocks * s.f_frsize) + u64(s.f_bfree * s.f_frsize) +
                    u64(s.f_bavail * s.f_frsize) + u64(s.f_files) + u64(s.f_ffree) + u64(s.f_ffree) + u32(0))
        if proc == 19:  # FSINFO
            fh = r.opaque(); a = self.attr(fh_path(fh))
            return (u32(0) + self.fattr(a) + u32(CHUNK) + u32(CHUNK) + u32(4096) +
                    u32(CHUNK) + u32(CHUNK) + u32(4096) + u32(4096) + u64(1 << 62) +
                    u32(0) + u32(1) + u32(0x001D))
        if proc == 20:  # PATHCONF
            fh = r.opaque(); a = self.attr(fh_path(fh))
            return u32(0) + self.fattr(a) + u32(255) + u32(255) + u32(1) + u32(1) + u32(0) + u32(0)
        if proc == 21:  # COMMIT
            fh, off, count = r.opaque(), r.u64(), r.u32()
            try:
                verf = r.take(8)
                return u32(0) + self.fattr(self.attr(fh_path(fh))) + verf
            except Exception:
                return u32(2)
        return None


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        while True:
            hdr = self.rfile.read(4)
            if len(hdr) < 4: return
            n = struct.unpack(">I", hdr)[0] & 0x7FFFFFFF
            msg = self.rfile.read(n)
            if len(msg) < n: return
            try:
                r = R(msg)
                xid, mtype, rpcvers, prog, vers, proc = r.u32(), r.u32(), r.u32(), r.u32(), r.u32(), r.u32()
                r.u32(); r.opaque()  # credential
                r.u32(); r.opaque()  # verifier
                if mtype != 0 or rpcvers != 2:
                    continue
                out = self.server.impl.handle(prog, proc, msg[r.o:])
                if out is None:
                    body = u32(xid) + u32(1) + u32(1) + u32(0) + u32(0) + u32(3)  # PROC_UNAVAIL
                else:
                    body = u32(xid) + u32(1) + u32(0) + u32(0) + u32(0) + u32(0) + out
            except Exception:
                body = u32(0) + u32(1) + u32(1) + u32(0) + u32(0) + u32(2)
            rec = struct.pack(">I", 0x80000000 | len(body)) + body
            self.wfile.write(rec); self.wfile.flush()


class Srv(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--host", default="10.126.35.46")
    ap.add_argument("--nfs-port", type=int, default=20490)
    ap.add_argument("--mount-port", type=int, default=20491)
    a = ap.parse_args()
    impl = Nfs(a.root)
    nfs = Srv((a.host, a.nfs_port), Handler); nfs.impl = impl
    mnt = Srv((a.host, a.mount_port), Handler); mnt.impl = impl
    threading.Thread(target=nfs.serve_forever, daemon=True).start()
    print(f"nfs {a.host}:{a.nfs_port} mount {a.host}:{a.mount_port} root {a.root}", flush=True)
    mnt.serve_forever()


if __name__ == "__main__":
    main()
