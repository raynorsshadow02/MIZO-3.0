"""
Standalone HTTP WAV Streaming Server for ESP32-S3 Speaker Song Playback.
Run from project root or `speaker test` directory:
    python "speaker test/song_server.py"
Serves `kalyani.wav` at http://10.60.84.52:8001/song.wav
"""

import os
import socket
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8001
SONG_FILE = Path(__file__).resolve().parent / "kalyani.wav"


class SongHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        if self.path not in ("/", "/song.wav", "/kalyani.wav"):
            self.send_response(404)
            self.send_header("Content-Length", "9")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b"Not found")
            return

        if not SONG_FILE.exists():
            msg = b"kalyani.wav missing"
            self.send_response(404)
            self.send_header("Content-Length", str(len(msg)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(msg)
            return

        file_size = SONG_FILE.stat().st_size
        print(f"[SONG SERVER] Streaming {SONG_FILE.name} ({file_size} bytes) to {self.client_address[0]}", flush=True)

        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(file_size))
        self.send_header("Connection", "close")
        self.end_headers()

        try:
            with open(SONG_FILE, "rb") as f:
                while True:
                    chunk = f.read(32768)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
            self.wfile.flush()
            print(f"[SONG SERVER] Finished streaming {SONG_FILE.name}", flush=True)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            print(f"[SONG SERVER] Client {self.client_address[0]} disconnected early.", flush=True)

    def log_message(self, format, *args):
        return


def _get_local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "10.60.84.52"


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    ip = _get_local_ip()
    print("=" * 60)
    print("  MIZO ESP32-S3 SONG STREAMING SERVER")
    print(f"  File       : {SONG_FILE.name} ({SONG_FILE.stat().st_size} bytes)")
    print(f"  Stream URL : http://{ip}:{PORT}/song.wav")
    print("=" * 60)
    server = ThreadingHTTPServer(("0.0.0.0", PORT), SongHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping song server.")
        server.server_close()
