"""python -m unittest discover tests"""
import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from hashlib import sha256

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lrc  # noqa: E402
import lrclib  # noqa: E402

SONG = lrc.Song("Static Harbor", 'Paper "Lanterns": no', "Glass Atlas", 95.4)
BODY = "[00:01.00]<00:01.00>Hold <00:01.40>on,<00:01.60> <00:02.00>1999<00:03.00>\n[00:04.00]yes\n[00:05.00]"


class Files(unittest.TestCase):
    def test_words_keep_their_spaces_and_pauses(self):
        line = lrc.parse(BODY)[0]
        self.assertEqual([(w.text, w.start_ms, w.end_ms) for w in line.words],
                         [("Hold ", 1000, None), ("on, ", 1400, 1600), ("1999", 2000, 3000)])
        self.assertEqual((line.text, line.end_ms), ("Hold on, 1999", 3000))

    def test_header_names_the_song_and_notices_edits(self):
        raw = lrc.with_header(SONG, BODY)
        self.assertEqual((lrc.song_of(raw).title, lrc.song_of(raw).duration), (SONG.title, 95))
        self.assertEqual(lrc.header(raw)["x-hash"], lrc.body_hash(raw))
        self.assertNotEqual(lrc.header(raw)["x-hash"], lrc.body_hash(raw.replace("01.40", "01.50")))
        self.assertIsNone(lrc.song_of(BODY))

    def test_problems(self):
        good = "\n".join(f"[00:{n:02d}.00]<00:{n:02d}.00>a <00:{n:02d}.40>b<00:{n:02d}.80>" for n in range(1, 9))
        self.assertEqual(lrc.problems(lrc.parse(good), 95), [])
        for bad, part in ((BODY, "1 of 2"), (good.replace("<00:03.40>", "<00:02.40>"), "back in time"),
                          (good.replace("<00:03.40>b<00:03.80>", "<00:04.40>b<00:04.80>"), "runs into")):
            self.assertIn(part, "\n".join(lrc.problems(lrc.parse(bad), 95)))
        self.assertIn("after the end", "\n".join(lrc.problems(lrc.parse(good), 3)))

    def test_lyricsfile_is_yaml(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("needs PyYAML")
        file = yaml.safe_load(lrc.lyricsfile(SONG, lrc.parse(BODY)))
        self.assertEqual(file["metadata"]["title"], SONG.title)
        self.assertEqual(file["lines"][0]["words"][2], {"text": "1999", "start_ms": 2000, "end_ms": 3000})
        self.assertEqual(file["lines"][1], {"text": "yes", "start_ms": 4000, "end_ms": 5000})
        self.assertEqual(file["plain"], "Hold on, 1999\nyes")


class Publishing(unittest.TestCase):
    def test_solves_the_challenge_and_sends_the_song(self):
        sent = {}
        target = "00" + "0F" + "F" * 60

        class Server(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path == "/api/request-challenge":
                    reply = json.dumps({"prefix": "abc", "target": target}).encode()
                else:
                    sent.update(json.loads(body), token=self.headers["X-Publish-Token"])
                    reply = b""
                self.send_response(201)
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        lrclib.SERVER = f"http://127.0.0.1:{server.server_port}"
        lrclib.publish(SONG, "lines: []")
        server.shutdown()
        prefix, nonce = sent["token"].split(":")
        self.assertLessEqual(sha256((prefix + nonce).encode()).hexdigest(), target.lower())
        self.assertEqual((sent["trackName"], sent["duration"], sent["lyricsfile"]), (SONG.title, 95.4, "lines: []"))

    def test_names(self):
        self.assertTrue(lrclib.same("Last Resort (2020)", "last resort"))
        self.assertTrue(lrclib.same("Кино", "КИНО"))
        self.assertFalse(lrclib.same("Part 1", "Part 2"))
        self.assertFalse(lrclib.same("Air", "Airbourne"))


if __name__ == "__main__":
    unittest.main()
