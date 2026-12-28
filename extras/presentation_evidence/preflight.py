"""Run the actual private regression suite, never synthesize deployment approvals."""
from pathlib import Path
import os
import time
import unittest
from . import dispatch,handover,leases,qualification,scoring
from .safety import require


class Results(unittest.TextTestResult):
    def startTest(self,test):
        self.ids=getattr(self,"ids",[])+[test.id()]
        super().startTest(test)


def main():
    os.umask(0o077)
    w=Path(__file__).resolve().parents[3]
    root=leases.directory(w)
    require(not (root/"drain.json").exists() and not (root/"retired.json").exists(),"Transfer underway")
    tested=run_suite(w)
    require(not (root/"drain.json").exists() and not (root/"retired.json").exists(),"Transfer underway")
    handover.durable(root/"tested.json",tested)
    print("Tested build",qualification.verified_tests(w,root))


def run_suite(w):
    """Return a verified binding without changing the installed monitor's files."""
    before=dispatch.revisions(w)
    suite=unittest.defaultTestLoader.discover("presentation_evidence",top_level_dir=".")
    result=unittest.TextTestRunner(resultclass=Results).run(suite)
    require(result.wasSuccessful() and not result.skipped and before==dispatch.revisions(w),
            "All deployment checks must pass on the same sources")
    require(qualification.REQUIRED<={s.split(".")[-1] for s in result.ids},"Missing mandatory test")
    return dict(registration=scoring.REGISTRATION,at=time.time(),
        tests=result.ids,success=result.wasSuccessful(),skips=result.skipped,count=result.testsRun,drivers=before)


if __name__=="__main__":
    main()
