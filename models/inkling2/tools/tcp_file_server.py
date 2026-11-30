#!/usr/bin/env python3
"""Read-only TCP file server for the board-side `tcp://host:port/path` GGUF reader.

Protocol: hello {u32 path_len, path} -> {u64 size}; then reads {u64 offset, u32 length} ->
{u32 nread, bytes}.  Only files below --root (or an --allow prefix) are served.
"""
import argparse
import os
import socket
import struct
import sys
import threading


def recv_all(conn, n):
    out = b""
    while len(out) < n:
        b = conn.recv(n - len(out))
        if not b:
            raise EOFError
        out += b
    return out


def handle(conn, roots):
    try:
        conn.settimeout(300)
        (plen,) = struct.unpack("<I", recv_all(conn, 4))
        if plen == 0 or plen > 4096:
            return
        req = recv_all(conn, plen).decode()
        path = None
        for root in roots:
            cand = os.path.join(root, req.lstrip("/"))
            if os.path.isfile(cand):
                path = os.path.realpath(cand)
                break
        if path is None or not any(path.startswith(os.path.realpath(r) + os.sep) for r in roots):
            conn.sendall(struct.pack("<Q", (1 << 64) - 1))
            print(f"DENY {req}", flush=True)
            return
        fd = os.open(path, os.O_RDONLY)
        size = os.fstat(fd).st_size
        conn.sendall(struct.pack("<Q", size))
        print(f"OPEN {path} {size}", flush=True)
        nreq = 0
        while True:
            hdr = recv_all(conn, 12)
            off, ln = struct.unpack("<QI", hdr)
            if off >= size:
                data = b""
            else:
                data = os.pread(fd, min(ln, size - off), off)
            conn.sendall(struct.pack("<I", len(data)) + data)
            nreq += 1
        os.close(fd)
    except (EOFError, ConnectionResetError, BrokenPipeError, socket.timeout):
        pass
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}", flush=True)
    finally:
        conn.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", action="append", required=True)
    ap.add_argument("--port", type=int, default=18716)
    a = ap.parse_args()
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("0.0.0.0", a.port))
    s.listen(8)
    print(f"serving {a.root} on {a.port}", flush=True)
    while True:
        c, _ = s.accept()
        threading.Thread(target=handle, args=(c, a.root), daemon=True).start()


if __name__ == "__main__":
    main()
