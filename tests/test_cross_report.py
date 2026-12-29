from pathlib import Path
import tempfile
import unittest

import cross_report
import quickstart


class CrossReport(unittest.TestCase):
    def test_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            first = folder / '论文 A.PDF'
            first.touch()
            (folder / '._metadata.pdf').touch()
            with self.assertRaisesRegex(SystemExit, '至少两篇'):
                cross_report.papers(folder)
            second = folder / '论文 B.pdf'
            second.touch()
            self.assertEqual(cross_report.papers(folder), [first.resolve(), second.resolve()])

    def test_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / 'review.html'
            files = {'a': folder / 'A & B.pdf', 'b': folder / '论文.pdf'}
            for letter, pdf in files.items():
                quickstart.sample(pdf, letter.upper())
            hit = dict(channel='photo', mirror=True, inverted=True, inliers=30,
                       a=dict(page=1, box=[54, 360, 135, 441], paper='a'),
                       b=dict(page=1, box=[189, 360, 270, 441], paper='b'))
            cross_report.render({'matches': [hit, hit]}, files, path)
            html = path.read_text(encoding='utf-8')
            self.assertEqual(html.count('data:image/png;base64,'), 4)
            self.assertIn('A &amp; B.pdf', html)
            self.assertIn('论文.pdf', html)
            self.assertIn('镜像 · 反色', html)
            cross_report.render({'matches': []}, files, path)
            self.assertIn('未检出', path.read_text(encoding='utf-8'))
