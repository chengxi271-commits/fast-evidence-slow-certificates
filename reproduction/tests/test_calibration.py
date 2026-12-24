import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from test_runner import StubBackend
import test_runner

spec = importlib.util.spec_from_file_location('run_live', Path(__file__).resolve().parents[1] / 'scripts' / 'run_live.py')
run_live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_live)


class CalibrationTests(unittest.TestCase):
    def test_resume_reuses_completed_calls(self):
        setup = test_runner.RunnerTests(); setup.setUp()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            run_live.calibrate([setup.task], StubBackend(), output, 2, 1)
            first = (output / 'calibration_calls.jsonl').read_text()
            class NoCalls(StubBackend):
                def generate(self, requests):
                    raise AssertionError('Completed calibration was recomputed')
            run_live.calibrate([setup.task], NoCalls(), output, 2, 1, resume=True)
            self.assertEqual(first, (output / 'calibration_calls.jsonl').read_text())
            laws = json.loads((output / 'calibration.json').read_text())
            self.assertEqual(len(laws), 4)
            self.assertTrue(all(v['samples'] == 1 for v in laws.values()))


if __name__ == '__main__':
    unittest.main()
