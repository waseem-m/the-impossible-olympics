"""Receipt tampering, nested paths, embedded text safety and the stand-alone programme."""
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import json
import unittest

from theatre import build as b


class FilmRoom(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.master = b.EXTRAS/"academy/films/Graduation_Day.mp4"

    def clone(self):
        folder = self.root/"A title & a number #1"
        folder.mkdir()
        for path in self.master.parent.glob("Graduation_Day*"):
            copyfile(path,folder/path.name)
        return folder/self.master.name

    def test_site(self):
        site,names = b.page(self.root,{},{})
        self.assertEqual(names[:2],["Red_Light_Green_Light","Graduation_Day"])
        self.assertIn('id="result" aria-live="polite" hidden',site)
        self.assertNotIn("@@PROGRAM@@",site)
        self.assertIn("data:image/jpeg;base64,",site)
        self.assertNotIn("https://",site)

    def test_altered_file(self):
        video = self.clone()
        with video.open("ab") as out:
            out.write(b"unexpected")
        with self.assertRaisesRegex(ValueError,"Altered movie"):
            b.check(video)

    def test_bad_master_reference(self):
        video = self.clone()
        copy = video.with_name(video.stem+"-copy.json")
        note = json.loads(copy.read_text())
        note["master_sha256"] = "0"*64
        copy.write_text(json.dumps(note))
        with self.assertRaisesRegex(ValueError,"Bad master link"):
            b.check(video)

    def test_relative_names_and_embedded_text(self):
        video = self.clone()
        self.assertEqual(b.relative(self.root,video),"A%20title%20%26%20a%20number%20%231/Graduation_Day.mp4")
        value = "<"+"/script> & ✓"
        escaped = b.encode(value)
        self.assertNotIn("<",escaped)
        self.assertEqual(json.loads(escaped),value)
        for options in (["unknown=."],["academy=.","academy=."]):
            with self.assertRaises(ValueError):
                b.mapping(options,{"academy"})


if __name__=="__main__":
    unittest.main()
