import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import img_index as ix
import img_forensics as images
import matching as m
import plot_forensics as plots
import cv2
import numpy as np
import pymupdf
import torch

torch.set_num_threads(1)


class Matching(unittest.TestCase):
    def test_device(self):
        with patch('torch.cuda.is_available', return_value=False), patch(
                'torch.backends.mps.is_available', return_value=True):
            self.assertEqual(m.device('auto'), 'mps')
            self.assertEqual(m.device('cpu'), 'cpu')
            with self.assertRaises(ValueError):
                m.device('cuda')
        with patch('torch.cuda.is_available', return_value=True):
            self.assertEqual(m.device('auto'), 'cuda')
        with patch.dict(os.environ, SA_MEMORY_GB='bad'):
            with self.assertRaises(ValueError):
                m.memory_profile()

    def test_lowe(self):
        torch.manual_seed(77)
        d = torch.nn.functional.normalize(torch.rand(43, 128))
        d[21:] = d[:22].clone()
        k = torch.rand(43, 3) * 200
        k[:, 0] = torch.arange(43) % 3
        k[21] = k[0]
        src = torch.arange(20)
        ref = torch.cdist(d[src], d)
        near = (k[src, :1] == k[:, 0]) & (torch.cdist(k[src, 1:], k[:, 1:]) < 40)
        ref[near] = 9
        v, j = ref.topk(2, largest=False)
        good = v[:, 0] < .8 * v[:, 1]
        expected = torch.stack((src[good], j[good, 0]), 1)
        with patch.multiple(m, ROWS=7, COLS=14):
            np.testing.assert_array_equal(m.lowe(d, k, src, 40, .8), expected.numpy())
        self.assertEqual(m.lowe(d, k, src[:0], 40, .8).shape, (0, 2))

    def test_crowd(self):
        torch.manual_seed(10)
        d = torch.nn.functional.normalize(torch.rand(86, 128)).half()
        d[44:] = d[:42]
        p = torch.arange(86, dtype=torch.int32) % 3
        sub = torch.arange(0, 86, 2)
        q = torch.arange(len(sub)) < 20
        src = q.nonzero().flatten()
        scores = d[sub[src]] @ d[sub].T
        scores[p[sub[src], None] == p[sub]] = -2
        v, j = scores.topk(ix.KNN + 1)
        dist = (2 - 2 * v.float()).clamp_min(0).sqrt()
        a, b = (dist[:, :4] < ix.CROWD * dist[:, -1:]).nonzero(as_tuple=True)
        expected = torch.stack((src[a], j[a, b]), 1)
        self.assertGreater(len(expected), 0)
        with patch.multiple(m, ROWS=9, COLS=7):
            self.assertTrue(torch.equal(ix.crowd(d, p, q, sub), expected))
            self.assertEqual(ix.crowd(d, p, p < 0).shape, (0, 2))

    def test_ivf(self):
        d = torch.nn.functional.normalize(torch.rand(101, 128)).half()
        with patch.object(ix, 'NCELL', 5), patch.object(m, 'ROWS', 8):
            cells = ix.ivf(d, torch.arange(len(d)), iters=2)
            self.assertEqual(cells.shape, (101, 2))
            self.assertTrue((cells[:, 0] != cells[:, 1]).all())

    def test_panels(self):
        v = torch.eye(7).repeat(2, 1)
        with patch.multiple(m, ROWS=3, COLS=4):
            actual = [(i, j) for i, j, _ in m.panel_matches(v, .95)]
        self.assertEqual(actual, [tuple(x) for x in (v @ v.T > .95).nonzero().tolist()])

    def test_pdf(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ix, 'IX', Path(tmp)):
            pdf = Path(tmp) / 'paper.pdf'
            img = np.random.default_rng(12).integers(0, 256, (224, 224), dtype=np.uint8)
            png = cv2.imencode('.png', img)[1].tobytes()
            with pymupdf.open() as doc:
                page = doc.new_page()
                for x in (36, 180):
                    page.insert_image(pymupdf.Rect(x, 360, x+81, 441), stream=png)
                doc.save(pdf)
            result = images.analyse(pdf)
            self.assertTrue(any(d['kind'] == 'dup' and d['inliers'] >= 15 for d in result['detections']))
            self.assertEqual(plots.analyse(pdf)['n_figures'], 2)
            ix.build('test', [tmp], per_region=50)
            with patch.object(m, 'GB', 0):  # force the scratch-file path
                ix.query('test')
            report = json.loads((Path(tmp) / 'test/matches.json').read_text())
            self.assertGreater(report['descriptors'], 0)
            self.assertEqual(report['matches'], [])

            other = Path(tmp) / 'second.pdf'
            with pymupdf.open() as doc:
                page = doc.new_page()
                page.insert_image(pymupdf.Rect(288, 360, 369, 441), stream=png)
                doc.save(other)
            ix.build('test', [tmp], per_region=50)
            ix.query('test')
            matches = json.loads((Path(tmp) / 'test/matches.json').read_text())['matches']
            self.assertTrue(any(hit['channel'] == 'photo' and hit['inliers'] >= 15
                                and hit['a']['paper'] != hit['b']['paper'] for hit in matches))

    def test_profile_boundaries(self):
        # One extra candidate forces a singleton tail. The last query also
        # crosses a row boundary and its best neighbour is in that tail.
        n = m.COLS + 1
        queries = m.ROWS + 1
        torch.manual_seed(42)
        d = torch.nn.functional.normalize(torch.rand(n, 128))
        d[-queries:] = d[:queries].clone()
        k = torch.zeros(n, 3)
        k[:, 0] = torch.arange(n)
        expected = torch.arange(n - queries, n)
        pairs = m.lowe(d, k, torch.arange(queries), 40, .8)
        np.testing.assert_array_equal(pairs[:, 1], expected.numpy())
        pairs = ix.crowd(d.half(), k[:, 0].int(), k[:, 0] < queries)
        self.assertTrue(torch.equal(pairs[:, 1], expected))
