"""Bring the loopback interface up inside a fresh Linux network namespace (no `ip` tool needed).

A new namespace (unshare --net) starts with `lo` DOWN, so even 127.0.0.1 fails. The dashboard
and some tests need loopback; this keeps internet access impossible while making localhost work.
"""
import fcntl
import socket
import struct

SIOCGIFFLAGS, SIOCSIFFLAGS, IFF_UP = 0x8913, 0x8914, 0x1

s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
ifr = struct.pack("16sH14s", b"lo", 0, b"\0" * 14)
flags = struct.unpack("16sH14s", fcntl.ioctl(s, SIOCGIFFLAGS, ifr))[1]
fcntl.ioctl(s, SIOCSIFFLAGS, struct.pack("16sH14s", b"lo", flags | IFF_UP, b"\0" * 14))
print("loopback up")
