"""Build a portable interactive HTML with seed-42 generator weights."""
import base64
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from experiment2b.game import LINES, LABELS
from experiment2b.split import load
from .generate import ARCH, Hypernetwork
from .specialist import Specialist


def encode(data):
    return base64.b64encode(data).decode('ascii')


def build(path):
    # Let NumPy supply the exact .npy headers, shapes and ZIP layout.
    # The offline UI fills in 89 little-endian floats and updates CRCs.
    stream = io.BytesIO()
    Specialist(np.zeros(89)).save(stream)
    raw = stream.getvalue()
    offsets = []
    with ZipFile(stream) as z:
        central = z.start_dir
        for entry in z.infolist():
            start = entry.header_offset
            assert not entry.compress_type and not entry.flag_bits
            offset = start + 30 + len(entry.filename) + int.from_bytes(raw[start+28:start+30], 'little')
            count = np.load(io.BytesIO(z.read(entry))).size
            offsets.append([offset, entry.file_size, count, start+14, central+16])
            central += 46 + len(entry.filename) + len(entry.extra) + len(entry.comment)
    nets = {}
    for name in ARCH:
        nets[name] = [[len(w), w.shape[1], encode(w.astype('<f8').tobytes()), b.tolist()]
                      for w, b in Hypernetwork(name).layers]
    info = dict(nets=nets, sizes=ARCH, lines=LINES, labels=LABELS,
                pools={''.join(map(str,c)):p for c,p in load().items() if p in ('training','validation')},
                archive=encode(raw), offsets=offsets)
    template = Path(__file__).with_name('lab.html').read_text(encoding='utf8')
    Path(path).write_text(template.replace('__INFO__',json.dumps(info)),encoding='utf8')


if __name__ == '__main__':
    build('Specialist-Lab.html')
