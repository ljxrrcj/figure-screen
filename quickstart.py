"""Run the image detector on a synthetic example or a local PDF."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import img_forensics as detector
import matching
import cv2
import numpy as np
import pymupdf


def sample(path):
    rng = np.random.default_rng(12)
    texture = rng.normal(36, 9, (225, 225))
    for x, y, r in rng.integers([0, 0, 3], [225, 225, 13], (95, 3)):
        cv2.circle(texture, (int(x), int(y)), int(r), float(rng.uniform(70, 215)), -1)
        cv2.circle(texture, (int(x), int(y)), int(r), 245, 1)
    pixels = np.clip(texture + rng.normal(0, 12, texture.shape), 0, 255).astype(np.uint8)
    png = cv2.imencode('.png', pixels)[1].tobytes()
    with pymupdf.open() as doc:
        page = doc.new_page(width=270, height=177)
        page.insert_text((27, 27), 'Figure Screen   /   Synthetic sample', fontsize=12)
        for x, label in [(27, 'A'), (162, 'B')]:
            page.insert_text((x, 54), label, fontsize=9)
            page.insert_image(pymupdf.Rect(x, 63, x + 81, 144), stream=png)
        doc.save(path)


def preview(pdf, hit, path):
    with pymupdf.open(pdf) as src, pymupdf.open() as report:
        page = report.new_page(width=504, height=306)
        navy = (.06, .15, .23)
        page.insert_text((20, 27), 'Figure Screen', fontsize=16, fontname='hebo', color=navy)
        metric = f"NCC {hit['ncc']}" if 'ncc' in hit else f"{hit['inliers']} inliers"
        page.insert_text((286, 26), f"{hit['kind'].upper()}    /    {metric}", fontsize=12, color=(0, .42, .38))
        for x, side in [(20, 'a'), (262, 'b')]:
            item = hit[side]
            source = src[item['page'] - 1]
            box = pymupdf.Rect(item['box'])
            clip = (box + (-6, -6, 6, 6)) & source.rect
            pix = source.get_pixmap(clip=clip, matrix=pymupdf.Matrix(3, 3))
            page.insert_text((x, 52), f"{side.upper()}    /    Page {item['page']}", fontsize=10, color=navy)
            page.insert_image(pymupdf.Rect(x, 62, x + 222, 284), pixmap=pix)
        page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdf', nargs='?', type=Path)
    parser.add_argument('--no-open', action='store_true', help='Skip macOS Preview')
    args = parser.parse_args()
    if args.pdf and not args.pdf.is_file():
        parser.error(f'找不到文件 {args.pdf}')
    root = Path('data/quickstart')
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=root)).resolve()
    pdf = args.pdf or out / 'sample.pdf'
    if not args.pdf:
        sample(pdf)
    print(f'正在分析 {pdf}  |  匹配 {matching.DEV}  |  SIFT {matching.FEATURE_DEVICE}', flush=True)
    result = detector.analyse(pdf)
    report = out / 'result.json'
    report.write_text(json.dumps(result, indent=2), encoding='utf-8')
    hits = result['detections']
    print(f"检测区域 {result['n_regions']}，候选 {len(hits)}。完整报告 {report}")
    if not hits:
        if not args.pdf:
            raise SystemExit('示例未检出预设重复图，请检查环境。')
        print('未发现重复候选。')
        return
    image = out / 'review.png'
    preview(pdf, hits[0], image)
    print(f"首组候选 {hits[0]['kind']}，对照图 {image}")
    if sys.platform == 'darwin' and not args.no_open:
        subprocess.run(['open', str(image)], check=False)


if __name__ == '__main__':
    main()
