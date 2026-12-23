"""Synthetic E10 tests. No solver or private archive required."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import reacting_check as check
else:
    import reacting_check as check


class TestReacting(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.meta = self.root / 'metadata.csv'
        self.meta.write_text('case,phi,p0,T0\nstartup-demo,1,100000,300\nhalf_dt-demo,1.0,1e5,300\n')
        self.rows = {}
        for role, count in [('startup', 30), ('half_dt', 30), ('on', 2), ('off', 2)]:
            signals = [0] * 4 if role == 'off' else [0.1, 0.01, 5, 2]
            p, t = (220000, 900) if role == 'startup' else (200000, 1000)
            self.rows[role] = [[i / 1e6, 100000, p, 300, t, *signals, 1e-8]
                               for i in range(1, count + 1)]
            self.save(role)

    def save(self, role):
        folder = self.root / (role + '-demo')
        folder.mkdir(exist_ok=True)
        with (folder / 'history.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(check.FIELDS)
            writer.writerows(self.rows[role])

    def test_cli(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            check.main([str(self.root)])
        report = json.loads(output.getvalue())
        self.assertNotIn('startup-demo', output.getvalue())
        self.assertEqual(report['distinct_operating_conditions'], 1)
        self.assertFalse(report['independent_condition_holdout_possible'])
        for key in ('p_max_Pa', 'T_max_K'):
            self.assertAlmostEqual(report['sensitivity'][key]['final_percent'], 10)
        self.assertAlmostEqual(report['sensitivity']['p_max_Pa']['maxima_series_rmse'], 20000)

    def test_earlier_frame(self):
        self.rows['startup'][9][2] = 300000
        self.save('startup')
        p = check.diagnose(self.root)['sensitivity']['p_max_Pa']
        self.assertEqual(p['largest_percent_at_us'], 10)
        self.assertEqual(p['largest_percent'], 50)

    def test_bad_samples(self):
        for role, column, value in [('off', 8, 1), ('off', 5, 0.01), ('startup', 9, .002),
                                    ('half_dt', 0, 2e-6), ('on', 1, 0), ('startup', 4, 'nan'),
                                    ('half_dt', 3, -1), ('startup', 9, -1e-8)]:
            with self.subTest(role=role, column=column):
                row = self.rows[role][0]
                old, row[column] = row[column], value
                self.save(role)
                with self.assertRaises(ValueError):
                    check.diagnose(self.root)
                row[column] = old
                self.save(role)

    def test_missing_heat_release(self):
        for row in self.rows['on']:
            row[8] = 0
        self.save('on')
        with self.assertRaisesRegex(ValueError, 'heat release'):
            check.diagnose(self.root)

    def test_truncated(self):
        self.rows['startup'].pop()
        self.save('startup')
        with self.assertRaisesRegex(ValueError, 'frames'):
            check.diagnose(self.root)

    def test_condition_mismatch(self):
        self.meta.write_text(self.meta.read_text().replace('1e5', '2e5'))
        with self.assertRaisesRegex(ValueError, 'confound'):
            check.diagnose(self.root)

    def test_ambiguous_archive(self):
        (self.root / 'off-extra').mkdir()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            check.main([str(self.root)])
        self.assertEqual(error.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
