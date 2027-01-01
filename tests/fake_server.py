"""A made-up Navidrome and LRCLIB in one, on this computer only."""
import hashlib
import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

USER, PASSWORD = "wordsync", "not a real password"


class Fake:
    def __init__(self, songs, records, audio):
        """songs: Subsonic entries; records: LRCLIB entries by title; audio: path of the file by song id"""
        self.songs, self.records, self.audio = songs, records, audio
        self.downloads, self.urls, self.broken, self.newest, self.soulbeet = [], [], 0, {}, False
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def send(self, data, kind="application/json", code=200):
                body = data if isinstance(data, bytes) else json.dumps(data).encode()
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                url = urllib.parse.urlsplit(self.path)
                fake.urls.append(self.path)
                if fake.soulbeet and url.path.startswith("/api/navidrome-proxy/rest/"):
                    return self.subsonic(url.path.removeprefix("/api/navidrome-proxy"), url.query)
                record = fake.records.get(dict(urllib.parse.parse_qsl(url.query)).get("track_name"))
                if url.path.startswith("/api/get/"):  # by number, usually newer
                    record = fake.newest.get(url.path.rsplit("/", 1)[1])
                    return self.send(record or {}, code=200 if record else 404)
                if url.path == "/api/search":
                    self.send([record] if record else [])
                elif record:
                    self.send(record)
                else:
                    self.send({}, code=404)

            def do_POST(self):
                fake.urls.append(self.path)
                if self.headers.get("User-Agent", "").startswith("Python-urllib"):  # as Cloudflare does
                    return self.send(b"<h1>error code: 1010</h1>", "text/html", 403)
                raw = self.rfile.read(int(self.headers["Content-Length"])).decode()
                if fake.soulbeet:  # its web pages can only be read
                    return self.send(b"", "text/plain", 405)
                self.subsonic(self.path, raw)

            def subsonic(self, path, raw):
                query = dict(urllib.parse.parse_qsl(raw, keep_blank_values=True))
                if query["u"] != USER or query["t"] != hashlib.md5((PASSWORD + query["s"]).encode()).hexdigest():
                    return self.send({"subsonic-response": {"status": "failed", "error": {"message": "Wrong username or password"}}})
                if path == "/rest/stream":
                    if fake.broken:
                        fake.broken -= 1
                        return self.send({}, code=503)
                    fake.downloads.append(query["id"])
                    with open(fake.audio[query["id"]], "rb") as fh:
                        return self.send(fh.read(), "audio/mpeg")
                answer = {"status": "ok"}
                if path == "/rest/search3":
                    start = int(query["songOffset"])
                    answer["searchResult3"] = {"song": fake.songs[start:start + int(query["songCount"])]}
                self.send({"subsonic-response": answer})

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def close(self):
        self.http.shutdown()
        self.http.server_close()
