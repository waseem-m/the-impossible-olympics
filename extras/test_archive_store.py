from pathlib import Path
from tempfile import TemporaryDirectory
import os
import unittest
from unittest.mock import patch

import archive_store as storage


class Storage(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.local=Path(tmp.name)/"workspace"
        self.remote=Path(tmp.name)/"shared"
        self.remote.mkdir(mode=0o700)
        self.folder=self.local/"branch/extras/results"
        env=patch.dict(os.environ,OLYMPICS_WORKSPACE=str(self.local),OLYMPICS_STORAGE="auto",
                       OLYMPICS_SHARED_ROOT=str(self.remote),OLYMPICS_RESERVE_GIB="0")
        env.start()
        self.addCleanup(env.stop)

    def test_mirror(self):
        with patch.object(storage,"EXTRAS",self.folder.parent):
            p=storage.artifacts("study","large.npz")
            self.assertEqual(p,self.folder/"artifacts/study/large.npz")
            p.parent.mkdir()
            p.write_bytes(b"original")
            self.assertTrue((self.folder/"artifacts").is_symlink())
            self.assertEqual(storage.artifacts("study/large.npz").read_bytes(),b"original")
            self.assertEqual((self.remote/p.relative_to(self.local)).read_bytes(),b"original")
            with self.assertRaises(OSError):
                storage.artifacts(expected=10**18)

    def test_conflict_and_failure(self):
        a=self.folder/"active"
        a.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            storage.bind(a)
        bad=self.folder/"broken"
        bad.symlink_to(self.remote/"absent")
        with self.assertRaises(OSError):
            storage.bind(bad)
        b=self.folder/"external"
        b.symlink_to(self.remote,target_is_directory=True)
        with self.assertRaises(OSError):
            storage.bind(b/"more")
        self.remote.chmod(0o755)
        with self.assertRaises(PermissionError):
            storage.bind(self.folder/"new")

    def test_portability(self):
        for name in ("../out","a/con.txt","x/COM1","space ","NUL","record:23","/tmp/escape","a?b"):
            with self.assertRaises(ValueError):
                storage.safe_relative(name)
        os.environ["OLYMPICS_STORAGE"]="local"
        x=storage.bind(self.folder/"local")
        self.assertTrue(x.is_dir())
        self.assertFalse(x.is_symlink())


if __name__=="__main__":
    unittest.main()
