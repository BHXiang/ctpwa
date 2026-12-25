"""tests/rootio/_proto_client.py — rootio helper 二进制协议的最小 Python 客户端（测试用）。

与 include/rootio/RootIOProtocol.h 及 CONTRACT §3 逐字节一致；不 import ctpwa。
"""
from __future__ import annotations

import os
import socket
import struct
import time

MAGIC = 0x524F494F
PROTOCOL_VERSION = 1
HEADER = struct.Struct("<IHHIQQI")  # magic, proto, msg_type, flags, payload_len, request_id, reserved
assert HEADER.size == 32

FLAG_ERROR = 0x1
FLAG_MORE = 0x2

MSG = {
    "HELLO": 1,
    "CHECK": 2,
    "READER_OPEN": 3,
    "READER_ENTRIES": 4,
    "READER_READ_TLV": 5,
    "READER_READ_DOUBLE": 6,
    "READER_CLOSE": 7,
    "RESULT_OPEN": 8,
    "RESULT_WRITE_LEGENDS": 9,
    "RESULT_WRITE_SAVED_WEIGHT": 10,
    "RESULT_WRITE_AXIS_LABELS": 11,
    "RESULT_WRITE_HIST1": 12,
    "RESULT_WRITE_HIST2": 13,
    "RESULT_WRITE_MATRIX": 14,
    "RESULT_WRITE_INTEGRALS": 15,
    "RESULT_CLOSE": 16,
    "WRITE_MC": 17,
    "TGEN_CREATE": 18,
    "TGEN_SET_SEED": 19,
    "TGEN_WEIGHT_MAX": 20,
    "TGEN_GENERATE": 21,
    "TGEN_DIAGNOSTICS": 22,
    "TGEN_DESTROY": 23,
    "SHUTDOWN": 24,
}


def enc_str(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<I", len(b)) + b


def enc_str_list(xs) -> bytes:
    return struct.pack("<I", len(xs)) + b"".join(enc_str(x) for x in xs)


def enc_f64_list(xs) -> bytes:
    return struct.pack("<Q", len(xs)) + struct.pack("<%dd" % len(xs), *xs)


class Reader:
    def __init__(self, data: bytes):
        self.b = data
        self.o = 0

    def u8(self):
        v = self.b[self.o]
        self.o += 1
        return v

    def u32(self):
        v = struct.unpack_from("<I", self.b, self.o)[0]
        self.o += 4
        return v

    def i32(self):
        v = struct.unpack_from("<i", self.b, self.o)[0]
        self.o += 4
        return v

    def u64(self):
        v = struct.unpack_from("<Q", self.b, self.o)[0]
        self.o += 8
        return v

    def i64(self):
        v = struct.unpack_from("<q", self.b, self.o)[0]
        self.o += 8
        return v

    def f64(self):
        v = struct.unpack_from("<d", self.b, self.o)[0]
        self.o += 8
        return v

    def s(self):
        n = self.u32()
        v = self.b[self.o : self.o + n].decode()
        self.o += n
        return v

    def slist(self):
        n = self.u32()
        return [self.s() for _ in range(n)]

    def flist(self):
        n = self.u64()
        v = list(struct.unpack_from("<%dd" % n, self.b, self.o))
        self.o += 8 * n
        return v

    def remaining(self):
        return len(self.b) - self.o


class ProtocolError(AssertionError):
    pass


class ProtoClient:
    """rootio helper 协议客户端；可直接接被接管 fd 或 UDS。"""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.next_rid = 0
        self.last_flags = 0
        self.last_rid = 0
        self.last_frame_count = 0

    # ---- 底层 framing ----
    def send_frame(self, msg_type, request_id, payload=b"", flags=0):
        hdr = HEADER.pack(MAGIC, PROTOCOL_VERSION, msg_type, flags, len(payload), request_id, 0)
        self.sock.sendall(hdr + payload)

    def send_request(self, name_or_type, payload=b"", request_id=None, flags=0):
        mtype = MSG[name_or_type] if isinstance(name_or_type, str) else int(name_or_type)
        if request_id is None:
            self.next_rid += 1
            request_id = self.next_rid
        self.send_frame(mtype, request_id, payload, flags)
        return request_id

    def _recv_exact(self, n):
        out = b""
        while len(out) < n:
            chunk = self.sock.recv(n - len(out))
            if not chunk:
                raise EOFError("connection closed by peer")
            out += chunk
        return out

    def recv_message(self):
        payload = b""
        flags = 0
        msg_type = None
        rid = None
        frames = 0
        while True:
            raw = self._recv_exact(HEADER.size)
            magic, proto, mt, fl, plen, r, reserved = HEADER.unpack(raw)
            if magic != MAGIC:
                raise ProtocolError(f"bad magic in response: {magic:#x}")
            if proto != PROTOCOL_VERSION:
                raise ProtocolError(f"unexpected protocol_version in response: {proto}")
            if reserved != 0:
                raise ProtocolError(f"non-zero reserved field: {reserved}")
            body = self._recv_exact(plen) if plen else b""
            payload += body
            flags |= fl
            frames += 1
            if msg_type is None:
                msg_type, rid = mt, r
            elif (mt, r) != (msg_type, rid):
                raise ProtocolError(f"chunk metadata mismatch: {(mt, r)} vs {(msg_type, rid)}")
            if not (fl & FLAG_MORE):
                break
        self.last_flags = flags
        self.last_rid = rid
        self.last_frame_count = frames
        rdr = Reader(payload)
        rc = rdr.i32()
        err = rdr.s()
        return {
            "msg_type": msg_type,
            "flags": flags,
            "request_id": rid,
            "rc": rc,
            "err": err,
            "reader": rdr,
            "payload": payload,
        }

    def request(self, name_or_type, payload=b"", expect_type=None):
        mtype = MSG[name_or_type] if isinstance(name_or_type, str) else int(name_or_type)
        rid = self.send_request(mtype, payload)
        resp = self.recv_message()
        if resp["msg_type"] != mtype:
            raise ProtocolError(f"response msg_type {resp['msg_type']} != request {mtype}")
        if expect_type is not None and resp["msg_type"] != expect_type:
            raise ProtocolError("unexpected msg_type")
        return resp

    # ---- 高层请求 ----
    def hello(
        self,
        protocol_version=PROTOCOL_VERSION,
        expected_abi_major=2,
        expected_abi_version="rootio-abi/2.0",
        expected_root_version="6.40.02",
    ):
        payload = (
            struct.pack("<II", protocol_version, expected_abi_major)
            + enc_str(expected_abi_version)
            + enc_str(expected_root_version)
        )
        resp = self.request("HELLO", payload)
        if resp["rc"] != 0:
            return resp
        r = resp["reader"]
        resp["info"] = {
            "protocol_version": r.u32(),
            "abi_version": r.s(),
            "abi_major": r.u32(),
            "root_build_version": r.s(),
            "root_runtime_version": r.s(),
            "helper_log": r.s(),
            "rootio_so": r.s(),
            "helper_pid": r.i64(),
            "parent_pid": r.i64(),
        }
        return resp

    def check(self):
        return self.request("CHECK")

    def reader_open(self, path, tree):
        resp = self.request("READER_OPEN", enc_str(str(path)) + enc_str(tree))
        if resp["rc"] == 0:
            resp["handle"] = resp["reader"].u64()
        return resp

    def reader_entries(self, handle):
        resp = self.request("READER_ENTRIES", struct.pack("<Q", handle))
        if resp["rc"] == 0:
            resp["entries"] = resp["reader"].i64()
        return resp

    def reader_read_tlv(self, handle, branches, offset, count):
        payload = (
            struct.pack("<Q", handle)
            + enc_str_list(branches)
            + struct.pack("<qq", offset, count)
        )
        resp = self.request("READER_READ_TLV", payload)
        if resp["rc"] == 0:
            resp["momenta"] = resp["reader"].flist()
        return resp

    def reader_read_double(self, handle, branch, offset, count):
        payload = (
            struct.pack("<Q", handle)
            + enc_str(branch)
            + struct.pack("<qq", offset, count)
        )
        resp = self.request("READER_READ_DOUBLE", payload)
        if resp["rc"] == 0:
            resp["values"] = resp["reader"].flist()
        return resp

    def reader_close(self, handle):
        return self.request("READER_CLOSE", struct.pack("<Q", handle))

    def result_open(self, path, mode="RECREATE"):
        resp = self.request("RESULT_OPEN", enc_str(str(path)) + enc_str(mode))
        if resp["rc"] == 0:
            resp["handle"] = resp["reader"].u64()
        return resp

    def result_write_legends(self, handle, legends):
        return self.request(
            "RESULT_WRITE_LEGENDS", struct.pack("<Q", handle) + enc_str_list(legends)
        )

    def result_write_saved_weight(
        self,
        handle,
        tree_title,
        total_weight,
        partial_names,
        partials,
        pair_names,
        pair_weights,
        mom_names,
        momenta,
    ):
        payload = (
            struct.pack("<Q", handle)
            + enc_str(tree_title)
            + struct.pack("<q", len(total_weight))
            + enc_f64_list(total_weight)
            + enc_str_list(partial_names)
            + enc_f64_list(partials)
            + enc_str_list(pair_names)
            + enc_f64_list(pair_weights)
            + enc_str_list(mom_names)
            + enc_f64_list(momenta)
        )
        return self.request("RESULT_WRITE_SAVED_WEIGHT", payload)

    def result_write_axis_labels(self, handle, dir_, xlabel, ylabel):
        return self.request(
            "RESULT_WRITE_AXIS_LABELS",
            struct.pack("<Q", handle) + enc_str(dir_) + enc_str(xlabel) + enc_str(ylabel),
        )

    def result_write_hist1(self, handle, dir_, name, nbins, lo, hi, contents):
        payload = (
            struct.pack("<Q", handle)
            + enc_str(dir_)
            + enc_str(name)
            + struct.pack("<idd", nbins, lo, hi)
            + enc_f64_list(contents)
        )
        return self.request("RESULT_WRITE_HIST1", payload)

    def result_write_hist2(self, handle, dir_, name, nx, lox, hix, ny, loy, hiy, contents):
        payload = (
            struct.pack("<Q", handle)
            + enc_str(dir_)
            + enc_str(name)
            + struct.pack("<iddidd", nx, lox, hix, ny, loy, hiy)
            + enc_f64_list(contents)
        )
        return self.request("RESULT_WRITE_HIST2", payload)

    def result_write_matrix(self, handle, name, n, values):
        payload = (
            struct.pack("<Q", handle)
            + enc_str(name)
            + struct.pack("<i", n)
            + enc_f64_list(values)
        )
        return self.request("RESULT_WRITE_MATRIX", payload)

    def result_write_integrals(self, handle, n_rec, w_rec, n_gen, w_gen, n_partials):
        payload = (
            struct.pack("<Q", handle)
            + struct.pack("<ddddi", n_rec, w_rec, n_gen, w_gen, n_partials)
        )
        return self.request("RESULT_WRITE_INTEGRALS", payload)

    def result_close(self, handle):
        return self.request("RESULT_CLOSE", struct.pack("<Q", handle))

    def write_mc(self, path, tree_name, tree_title, branches, momenta, weights=None):
        n_events = len(momenta) // max(1, len(branches) * 4) if branches else 0
        payload = (
            enc_str(str(path))
            + enc_str(tree_name)
            + enc_str(tree_title)
            + enc_str_list(branches)
            + struct.pack("<q", n_events)
            + enc_f64_list(momenta)
            + (b"\x01" + enc_f64_list(weights) if weights is not None else b"\x00")
        )
        return self.request("WRITE_MC", payload)

    def tgen_create(self, mother_mass, daughter_masses, seed):
        payload = (
            struct.pack("<d", mother_mass)
            + enc_f64_list(daughter_masses)
            + struct.pack("<Q", seed)
        )
        resp = self.request("TGEN_CREATE", payload)
        if resp["rc"] == 0:
            resp["handle"] = resp["reader"].u64()
        return resp

    def tgen_set_seed(self, handle, seed):
        return self.request("TGEN_SET_SEED", struct.pack("<QQ", handle, seed))

    def tgen_weight_max(self, handle):
        resp = self.request("TGEN_WEIGHT_MAX", struct.pack("<Q", handle))
        if resp["rc"] == 0:
            resp["wtmax"] = resp["reader"].f64()
        return resp

    def tgen_generate(self, handle, n_events):
        resp = self.request("TGEN_GENERATE", struct.pack("<Qq", handle, n_events))
        if resp["rc"] == 0:
            r = resp["reader"]
            resp["trials"] = r.i64()
            resp["n_events"] = r.i64()
            resp["n_daughters"] = r.i32()
            resp["momenta"] = r.flist()
            resp["base_weights"] = r.flist()
        return resp

    def tgen_diagnostics(self, handle):
        resp = self.request("TGEN_DIAGNOSTICS", struct.pack("<Q", handle))
        if resp["rc"] == 0:
            r = resp["reader"]
            resp["last_swapped"] = r.i32()
            resp["last_restored"] = r.i32()
            resp["restore_count"] = r.u64()
        return resp

    def tgen_destroy(self, handle):
        return self.request("TGEN_DESTROY", struct.pack("<Q", handle))

    def shutdown(self):
        return self.request("SHUTDOWN")

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


def connect_endpoint(endpoint: str, timeout: float = 15.0) -> ProtoClient:
    """按 descriptor endpoint（"fd:<n>" 或 "uds:<path>"）建立 ProtoClient。"""
    if endpoint.startswith("fd:"):
        fd = int(endpoint[3:])
        return ProtoClient(socket.socket(fileno=fd))
    if endpoint.startswith("uds:"):
        path = endpoint[4:]
        deadline = time.monotonic() + timeout
        last_err = None
        while time.monotonic() < deadline:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                s.connect(path)
                return ProtoClient(s)
            except OSError as exc:
                last_err = exc
                s.close()
                time.sleep(0.02)
        raise TimeoutError(f"could not connect to UDS {path}: {last_err}")
    raise ValueError(f"unsupported endpoint: {endpoint!r}")
