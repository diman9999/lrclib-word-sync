"""Everything around the timing: the server, the journal and the sorting. No model is needed."""
import os
import sys
import tempfile
import unittest
import uuid
import wave
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import lrclib
import navidrome
from fake_server import PASSWORD, USER, Fake

LINES = "[00:01.00]Hold on\n[00:05.00]Again"
TIMED = "[00:01.10]<00:01.10>Hold <00:02.00>on<00:03.00>\n[00:05.10]<00:05.10>Again<00:06.00>"
GOOD = {"voiced": 0.97, "confirmed": 1.0}


def record(title, words=False, **more):
    return {"id": 1, "artistName": "Band", "trackName": title, "albumName": "Album", "duration": 40,
            "syncedLyrics": LINES, "hasWordSync": words, **more}


class Working(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = os.path.join(folder.name, "out")
        audio = os.path.join(folder.name, "a.wav")
        with wave.open(audio, "wb") as fh:
            fh.setparams((1, 2, 8000, 0, "NONE", ""))
            fh.writeframes(bytes(2 * 8000 * 40))
        names = {"a": "Good", "b": "Has words", "c": "Unknown", "d": "Other text", "e": "Good"}
        songs = [{"id": k, "artist": "Band", "title": v, "album": "Album", "duration": 40, "suffix": "wav"} for k, v in names.items()]
        songs.append({"id": "f", "artist": "Band", "title": "Concert", "duration": 5000, "suffix": "wav"})
        self.fake = Fake(songs, {
            "Good": record("Good"), "Has words": record("Has words", True),
            "Other text": record("Other text", syncedLyrics="[00:01.00]Something else"),
        }, dict.fromkeys("abcdef", audio))
        self.addCleanup(self.fake.close)
        for patch in (mock.patch.object(lrclib, "SERVER", self.fake.url), mock.patch.object(navidrome, "PAGE", 2),
                      mock.patch.object(navidrome, "WORK", os.path.join(folder.name, "work")), mock.patch("builtins.print")):
            patch.start()
            self.addCleanup(patch.stop)
        self.server = navidrome.Server({"url": self.fake.url, "user": USER, "password": PASSWORD})
        self.slept = []

    def run_it(self, timer=lambda *_: (TIMED, GOOD), limit=None, again=False):
        journal = navidrome.Journal(os.path.join(self.out, "journal.jsonl"))
        navidrome.work(self.server, journal, timer, self.out, limit, None, 0, again, self.slept.append)
        return {key: entry["result"] for key, entry in journal.done.items()}

    def test_only_songs_without_word_times_are_downloaded_and_none_is_kept(self):
        self.assertEqual(self.run_it(), {
            "a": "ready", "b": "has word times", "c": "no lyrics", "d": "check", "e": "ready", "f": "skipped"})
        self.assertEqual(self.fake.downloads, ["a", "d", "e"])
        self.assertFalse(os.path.exists(navidrome.WORK))
        self.assertEqual(sorted(os.listdir(os.path.join(self.out, "ready"))), ["Band - Good [e].lrc", "Band - Good.lrc"])

    def test_word_times_published_a_minute_ago_count_although_the_search_is_older(self):
        self.fake.newest["1"] = record("Good", True)
        self.assertEqual(self.run_it()["a"], "has word times")
        self.assertEqual(self.fake.downloads, [])

    def test_the_next_run_goes_on_where_the_last_one_ended(self):
        self.assertEqual(self.run_it(limit=1), {"a": "ready"})
        self.assertEqual(len(self.run_it()), 6)
        self.run_it()
        self.assertEqual(self.fake.downloads, ["a", "d", "e"])

    def test_half_a_line_in_the_journal_is_ignored(self):
        self.run_it(limit=1)
        with open(os.path.join(self.out, "journal.jsonl"), "a", encoding="utf-8") as fh:
            fh.write('{"id": "b", "res')
        self.assertEqual(set(navidrome.Journal(os.path.join(self.out, "journal.jsonl")).done), {"a"})
        self.run_it()
        self.assertEqual(len(navidrome.Journal(os.path.join(self.out, "journal.jsonl")).done), 6)

    def test_a_server_that_restarts_is_waited_for(self):
        self.fake.broken = 1
        self.assertEqual(self.run_it(limit=1), {"a": "ready"})
        self.assertIn(30, self.slept)

    def test_a_broken_song_does_not_stop_the_rest_but_a_full_graphics_card_waits(self):
        calls = []

        def timer(*_):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("CUDA out of memory")
            if len(calls) == 2:
                raise ValueError("the lyrics do not fit the song")
            return TIMED, GOOD

        result = self.run_it(timer)
        self.assertEqual((result["a"], result["e"]), ("failed", "ready"))
        self.assertIn(30, self.slept)

    def test_the_login_is_never_in_an_address(self):
        self.run_it()
        self.assertFalse([url for url in self.fake.urls if USER in url or "t=" in url.replace("artist", "")])

    def test_the_address_of_soulbeet_works_too(self):
        login = {"url": self.fake.url, "user": USER, "password": PASSWORD}
        self.assertEqual(navidrome.reach(login), login)
        self.fake.soulbeet = True
        through = navidrome.reach(login)
        self.assertEqual(through["url"], self.fake.url + "/api/navidrome-proxy")
        self.assertEqual(navidrome.reach(through), through)
        with self.assertRaisesRegex(navidrome.ServerError, "Wrong username"):
            navidrome.reach({**login, "password": "x"})
        self.server = navidrome.Server(through)
        self.assertEqual(self.run_it()["a"], "ready")
        self.assertEqual(self.fake.downloads, ["a", "d", "e"])
        self.assertFalse([url for url in self.fake.urls if "not+a+real" in url or "not%20a" in url])

    def test_a_wrong_password_is_an_error(self):
        with self.assertRaisesRegex(navidrome.ServerError, "Wrong username"):
            navidrome.Server({"url": self.fake.url, "user": USER, "password": "x"}).ask("ping")


    def test_a_refusal_says_who_refused(self):
        with mock.patch.dict(lrclib.HEADERS, {"User-Agent": "Python-urllib/3"}):
            with self.assertRaises(navidrome.urllib.error.HTTPError) as caught:
                self.server.ask("ping")
        self.assertIn("error code: 1010", navidrome.refusal(caught.exception))


class Sorting(unittest.TestCase):
    def test_doubts(self):
        self.assertEqual(navidrome.doubts(TIMED, record("x"), 40, GOOD), [])
        for body, rec, length, stats in (
            (TIMED, record("x", syncedLyrics="[00:01.00]Hold\n[00:05.00]Again"), 40, GOOD),
            (TIMED, record("x", syncedLyrics="[00:03.00]Hold on\n[00:07.00]Again"), 40, GOOD),
            (TIMED, record("x"), 42, GOOD),
            (TIMED, record("x"), 40, {"voiced": 0.7, "confirmed": 1.0}),
            (TIMED, record("x"), 40, {"voiced": 0.97, "confirmed": 0.2}),
            (LINES, record("x"), 40, GOOD),
        ):
            self.assertTrue(navidrome.doubts(body, rec, length, stats))

    def test_addresses(self):
        self.assertEqual(navidrome.clean_url("music.example.com/"), "https://music.example.com")
        self.assertEqual(navidrome.clean_url("https://a.example.com/app/#/album?x=1"), "https://a.example.com")
        self.assertEqual(navidrome.clean_url("https://a.example.com/music/"), "https://a.example.com/music")
        for url in ("http://192.168.1.5:4533", "http://nas:4533", "http://100.100.1.2:4533", "http://nas.some-name.ts.net:4533"):
            self.assertEqual(navidrome.clean_url(url), url)
        for url in ("http://music.example.com", "http://8.8.8.8", "http://ts.net.example.com", "ftp://nas", "https://"):
            with self.assertRaises(navidrome.ServerError):
                navidrome.clean_url(url)

    def test_a_password_can_be_typed_corrected_and_pasted(self):
        with mock.patch("builtins.print"):
            for keys, password in (("ab\bc \r", "ac "), ("\x16\r", "pässword&%"), ("a\xe0Hb\x16\r", "abpässword&%")):
                self.assertEqual(navidrome.read_password("", iter(keys).__next__, lambda: "pässword&%\r\n"), password)

    def test_file_names_stay_in_their_folder(self):
        track = navidrome.Track("1", navidrome.lrc.Song("../..", 'a/b\\c:"?', "", 1), "mp3")
        self.assertEqual(os.path.dirname(navidrome.target("out", track)), "out")

    @unittest.skipUnless(os.name == "nt", "Windows only")
    def test_the_login_comes_back_from_the_credential_manager(self):
        import ctypes
        name = f"lrclib-word-sync/test-{uuid.uuid4()}"
        login = {"url": "https://nas", "user": "ü", "password": "пароль"}
        self.assertIsNone(navidrome.load_login(name))
        try:
            navidrome.save_login(login, name)
            self.assertEqual(navidrome.load_login(name), login)
        finally:
            ctypes.WinDLL("advapi32").CredDeleteW(ctypes.c_wchar_p(name), 1, 0)


if __name__ == "__main__":
    unittest.main()
