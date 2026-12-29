"""Local cross-paper quickstart. The report contains its own image crops."""
from base64 import b64encode
from html import escape
import json
from pathlib import Path
import tempfile

import pymupdf
import torch

import img_index as index


def papers(folder):
    files = sorted(p.resolve() for p in folder.iterdir()
                   if p.is_file() and p.suffix.lower() == '.pdf' and not p.name.startswith('.'))
    if len(files) < 2:
        raise SystemExit('请在文件夹顶层放入至少两篇 PDF。')
    if len({p.stem.casefold() for p in files}) != len(files):
        raise SystemExit('PDF 文件名重复，请改用不同的文件名（忽略大小写）。')
    return files


def panel(pdf, item):
    with pymupdf.open(pdf) as doc:
        page = doc[item['page'] - 1]
        clip = (pymupdf.Rect(item['box']) + (-8, -8, 8, 8)) & page.rect
        scale = min(4, 960 / max(clip.width, clip.height))
        pix = page.get_pixmap(clip=clip, matrix=pymupdf.Matrix(scale, scale))
        data = b64encode(pix.tobytes('png')).decode('ascii')
    label = f"{escape(pdf.name)} · 第 {item['page']} 页"
    return (f'<figure><figcaption>{label}</figcaption>'
            f'<img loading="lazy" alt="{label}" src="data:image/png;base64,{data}"></figure>')


def render(report, files, path):
    hits = report['matches']
    with path.open('w', encoding='utf-8') as html:
        html.write("""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>跨论文图片查重 · Figure Screen</title>
<style>
body{margin:4% auto;padding:0 4%;max-width:990px;background:#f2f6f5;color:#112c3e;
font:16px/1.65 system-ui,sans-serif}h1{font-size:clamp(22px,4vw,34px);margin:6px 0}
strong,h2{color:#006c62;font-size:16px}section{background:white;border:1px solid #d5e2df;
border-radius:14px;margin:24px 0;padding:2%}h2{margin:0 0 12px}
div{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:2%}
figure{margin:0;display:flex;flex-direction:column}figcaption{overflow-wrap:anywhere;margin-bottom:10px}
img{width:100%;height:clamp(130px,36vw,420px);object-fit:contain;background:#f2f6f5;margin-top:auto}
</style><body><strong>FIGURE SCREEN　/　跨论文图片查重</strong>""")
        html.write(f"<h1>{len(files)} 篇论文 · {len(hits)} 组候选</h1>")
        html.write('<p>请对照原文图注核实用途。相似图片可能来自共用对照组或合理引用。</p>')
        if not hits:
            html.write('<p>未检出跨论文重复候选。完全相同的 PDF 和疑似版式模板会被过滤。</p>')
        for i, hit in enumerate(hits, 1):
            tags = ['图片' if hit['channel'] == 'photo' else '曲线']
            if hit['mirror']:
                tags.append('镜像')
            if hit['inverted']:
                tags.append('反色')
            html.write(f"<section><h2>#{i:02}　{' · '.join(tags)}　/　{hit['inliers']} 个内点</h2><div>")
            for side in ('a', 'b'):
                item = hit[side]
                html.write(panel(files[item['paper']], item))
            html.write('</div></section>')
        html.write('</body></html>')


def compare(folder, out):
    files = papers(folder)
    report = out / 'matches.json'
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp).resolve()
        for i, pdf in enumerate(files, 1):
            print(f'[{i}/{len(files)}] {pdf.name}', flush=True)
            try:
                with pymupdf.open(pdf) as doc:
                    if doc.needs_pass:
                        raise SystemExit(f'{pdf.name} 需要密码，请先提供解密后的副本。')
                record = index.build_one(pdf, invert=True)
            except (pymupdf.FileDataError, pymupdf.EmptyFileError) as exc:
                raise SystemExit(f'无法读取 {pdf.name}，请检查 PDF。') from exc
            record['pdf'] = str(pdf)
            torch.save(record, work / (pdf.stem + '.pt'))
            del record
        print('正在匹配跨论文图片和曲线…', flush=True)
        index.query(work)
        (work / 'matches.json').replace(report)
    result = json.loads(report.read_text(encoding='utf-8'))
    path = out / 'review.html'
    render(result, {pdf.stem: pdf for pdf in files}, path)
    print(f"{len(files)} 篇论文，{len(result['matches'])} 组候选。对照报告 {path}")
    print(f'详细结果 {report}')
    return path, len(result['matches'])
