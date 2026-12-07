#!/usr/bin/env python3
"""End-to-end verification for Haru-122B Web UI server & /v1/dialogue."""

import argparse
import base64
import json
import math
import os
import socket
import statistics
import struct
import time
import urllib.request
import wave

FULL_CARD_START = {
    "type": "start",
    "sample_rate": 24000,
    "language": "ja",
    "name": "ハル",
    "other_name": "あなた",
    "gender": "female",
    "backchannel": "mid",
    "persona": "明るくて聞き上手な友達。自然な日本語の話し言葉で、テンポよく楽しく会話する。",
    "relationship": "気心の知れた親しい友達",
    "situation": "夜のちょっとした雑談電話",
    "speak_first": True,
    "guidance_scale": 1.5,
    "eop_bias": 0.0,
    "temperature": 0.7,
    "max_seconds": 600,
}


class WsClient:
    def __init__(self, host, port, path):
        self.sock = socket.create_connection((host, port), timeout=30)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        key = base64.b64encode(os.urandom(16)).decode()
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode())
        resp = b""
        while b"\r\n\r\n" not in resp:
            resp += self.sock.recv(1024)
        status = resp.splitlines()[0].decode(errors="replace")
        if "101" not in status:
            raise RuntimeError(f"WebSocket upgrade failed: {status}")

    def send(self, opcode, payload):
        mask = os.urandom(4)
        n = len(payload)
        hdr = bytearray([0x80 | opcode])
        if n < 126:
            hdr.append(0x80 | n)
        elif n < 65536:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", n))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", n))
        hdr.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(hdr) + masked)

    def _rx(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise EOFError("WebSocket closed unexpectedly")
            buf.extend(chunk)
        return bytes(buf)

    def recv(self):
        b1, b2 = self._rx(2)
        op = b1 & 0x0F
        n = b2 & 0x7F
        if n == 126:
            n = struct.unpack("!H", self._rx(2))[0]
        elif n == 127:
            n = struct.unpack("!Q", self._rx(8))[0]
        return op, self._rx(n)

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


def get_json(host, port, path):
    with urllib.request.urlopen(f"http://{host}:{port}{path}", timeout=10) as r:
        return json.loads(r.read().decode())


def check_static_assets(host, port):
    for path in ["/haru/", "/haru/styles.css", "/haru/app.js", "/haru/recorder-worklet.js", "/haru/playback-worklet.js"]:
        with urllib.request.urlopen(f"http://{host}:{port}{path}", timeout=5) as r:
            assert r.status == 200, f"{path} -> {r.status}"
            cc = r.headers.get("Cache-Control", "")
            assert "no-store" in cc, f"{path} missing no-store Cache-Control: {cc!r}"
    print("[PASS] All static Web UI assets returned HTTP 200 with Cache-Control: no-store")


def test_reload_takeover(host, port):
    ws_a = WsClient(host, port, "/v1/dialogue")
    ws_a.send(1, json.dumps(FULL_CARD_START).encode())
    _, data = ws_a.recv()
    assert json.loads(data.decode()).get("type") == "started"
    while ws_a.recv()[0] != 2:
        pass

    t0 = time.perf_counter()
    ws_b = WsClient(host, port, "/v1/dialogue")
    ws_b.send(1, json.dumps(FULL_CARD_START).encode())
    _, data = ws_b.recv()
    started_b = json.loads(data.decode())
    assert started_b.get("type") == "started", f"WS-B takeover failed: {started_b}"
    while ws_b.recv()[0] != 2:
        pass
    takeover_sec = time.perf_counter() - t0
    print(f"[PASS] Auto-Takeover on reload succeeded in {takeover_sec:.2f}s (0x 409!)")
    assert takeover_sec < 2.5

    ws_b.send(1, json.dumps({"type": "hang_up"}).encode())
    while True:
        op, data = ws_b.recv()
        if op == 1 and json.loads(data.decode()).get("type") == "end":
            break
    ws_b.close()
    ws_a.close()


def test_reset_beacon(host, port):
    ws = WsClient(host, port, "/v1/dialogue")
    ws.send(1, json.dumps(FULL_CARD_START).encode())
    _, data = ws.recv()
    assert json.loads(data.decode()).get("type") == "started"
    while ws.recv()[0] != 2:
        pass

    t0 = time.perf_counter()
    req = urllib.request.Request(f"http://{host}:{port}/v1/dialogue/reset", data=b"", method="POST")
    with urllib.request.urlopen(req, timeout=5) as r:
        assert r.status == 200 and json.loads(r.read().decode()).get("ok") is True

    ws.sock.settimeout(2.0)
    closed = False
    try:
        while True:
            op, _ = ws.recv()
            if op == 8:
                closed = True
                break
    except EOFError:
        closed = True
    reset_sec = time.perf_counter() - t0
    ws.close()
    assert closed
    print(f"[PASS] POST /v1/dialogue/reset released active session in {reset_sec:.2f}s")


def load_pcm(wav_path, num_frames):
    need_bytes = num_frames * 3200 * 2
    if wav_path and os.path.exists(wav_path):
        with wave.open(wav_path, "rb") as w:
            assert w.getframerate() == 24000 and w.getnchannels() == 1
            pcm = w.readframes(3200 * num_frames)
        if len(pcm) < need_bytes:
            pcm += b"\x00" * (need_bytes - len(pcm))
        return pcm[:need_bytes]
    return b"\x00" * need_bytes


def run_call_test(host, port, label, num_frames, wav_path=None, max_prefill_sec=6.5, custom_name=None):
    pcm_all = load_pcm(wav_path, num_frames)
    start_msg = json.loads(json.dumps(FULL_CARD_START))
    if custom_name:
        start_msg["name"] = custom_name

    t0 = time.perf_counter()
    ws = WsClient(host, port, "/v1/dialogue")
    ws.send(1, json.dumps(start_msg).encode())
    _, data = ws.recv()
    assert json.loads(data.decode()).get("type") == "started"

    texts = []
    out_pcm = bytearray()
    while True:
        op, data = ws.recv()
        if op == 1:
            m = json.loads(data.decode())
            if m.get("type") == "text":
                texts.append(m["text"])
        elif op == 2:
            out_pcm.extend(data)
            break
    prefill_sec = time.perf_counter() - t0

    frame_lat_ms = []
    covs, hits = [], []
    for f in range(num_frames):
        base = f * 6400
        ws.send(2, pcm_all[base:base + 3200])
        t_f0 = time.perf_counter()
        ws.send(2, pcm_all[base + 3200:base + 6400])
        while True:
            op, data = ws.recv()
            if op == 1:
                m = json.loads(data.decode())
                if m.get("type") == "text":
                    texts.append(m["text"])
                elif m.get("type") == "error":
                    raise RuntimeError(f"Server error at frame {f}: {m}")
            elif op == 2:
                frame_lat_ms.append((time.perf_counter() - t_f0) * 1000.0)
                out_pcm.extend(data)
                break
        if f in (0, 4, 9) or (f + 1) % 10 == 0:
            st = get_json(host, port, "/v1/haru/stats")
            covs.append(st["weight_cov_pct"])
            hits.append(st["hit_pct"])

    ws.send(1, json.dumps({"type": "hang_up"}).encode())
    while True:
        op, data = ws.recv()
        if op == 1 and json.loads(data.decode()).get("type") == "end":
            break
    ws.close()

    samples = struct.unpack(f"<{len(out_pcm)//2}h", out_pcm)
    rms = math.sqrt(sum((x / 32768.0) ** 2 for x in samples) / max(1, len(samples)))
    peak = max(abs(x) / 32768.0 for x in samples) if samples else 0.0
    lat_s = sorted(frame_lat_ms)
    p50 = statistics.median(frame_lat_ms)
    p95 = lat_s[min(len(lat_s) - 1, int(0.95 * len(lat_s)))]
    mx = max(frame_lat_ms)
    over_budget = sum(1 for x in frame_lat_ms if x > 133.33)
    print(f"[{label}] prefill={prefill_sec:.2f}s | p50={p50:.1f}ms p95={p95:.1f}ms max={mx:.1f}ms over133ms={over_budget}")
    print(f"  Arena mean hit={statistics.mean(hits):.1f}% cov={statistics.mean(covs):.1f}% | peak={peak:.3f} rms={rms:.4f}")
    print(f"  Text: {''.join(texts).strip()!r}")
    assert prefill_sec < max_prefill_sec
    assert over_budget == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("HARU_PORT", "8998")))
    ap.add_argument("--wav", default=None, help="Optional 24kHz mono PCM16 WAV input")
    ap.add_argument("--frames", type=int, default=40)
    args = ap.parse_args()

    check_static_assets(args.host, args.port)
    st0 = get_json(args.host, args.port, "/v1/haru/stats")
    print("[INIT STATS]", json.dumps(st0))
    assert st0["active"] and st0["turbo_capable"]

    run_call_test(args.host, args.port, f"CALL-1 ({args.frames}f)", args.frames, wav_path=args.wav, max_prefill_sec=6.5)
    time.sleep(0.1)
    test_reload_takeover(args.host, args.port)
    time.sleep(0.1)
    test_reset_beacon(args.host, args.port)
    time.sleep(0.1)
    run_call_test(args.host, args.port, "CALL-2 (cached reconnect 20f)", 20, wav_path=args.wav, max_prefill_sec=0.5)
    print("[ALL E2E CHECKS PASSED]")


if __name__ == "__main__":
    main()
