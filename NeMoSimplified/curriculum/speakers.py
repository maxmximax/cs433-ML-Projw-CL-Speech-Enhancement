"""Speaker groups (healthy / pathological / unknown) from the PVQD demographics sheet.

The "Diagnosis" column of Demographics.xlsx holds:
  N                       -> healthy (no voice disorder)
  Y or a named disorder   -> pathological (MTD, atrophy, VF paralysis, ...)
  empty                   -> unknown (e.g. the BL speakers; BL is a location code)

The .xlsx is read with the standard library (an .xlsx is a zip of XML files),
so no openpyxl is needed on GNoto or Kuma.

Run from NeMoSimplified/ to print the groups of a manifest:
    python3 -m curriculum.speakers ../data/pvqd_enh_chime/dataset_val.json
"""
import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

HEALTHY, PATHOLOGICAL, UNKNOWN = 'healthy', 'pathological', 'unknown'
GROUPS = (HEALTHY, PATHOLOGICAL, UNKNOWN)

_NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'


def default_demographics(manifest_path) -> Path:
    """Demographics.xlsx sits in the dataset folder, next to the manifests."""
    return Path(manifest_path).parent / 'Ratings Spreadsheets' / 'Demographics.xlsx'


def read_xlsx(path) -> list[dict[str, str]]:
    """Rows of the first sheet as {column letter: cell text}."""
    with zipfile.ZipFile(path) as z:
        shared = []
        if 'xl/sharedStrings.xml' in z.namelist():
            for si in ET.fromstring(z.read('xl/sharedStrings.xml')).iter(f'{_NS}si'):
                shared.append(''.join(t.text or '' for t in si.iter(f'{_NS}t')))
        sheet = ET.fromstring(z.read('xl/worksheets/sheet1.xml'))

    rows = []
    for row in sheet.iter(f'{_NS}row'):
        cells = {}
        for c in row.iter(f'{_NS}c'):
            column = re.match(r'[A-Z]+', c.get('r')).group()
            value = c.find(f'{_NS}v')
            if c.get('t') == 's' and value is not None:
                cells[column] = shared[int(value.text)]
            elif c.get('t') == 'inlineStr':
                cells[column] = ''.join(t.text or '' for t in c.iter(f'{_NS}t'))
            else:
                cells[column] = value.text if value is not None else ''
        rows.append(cells)
    return rows


def diagnosis_to_group(diagnosis: str) -> str:
    diagnosis = (diagnosis or '').strip()
    if not diagnosis:
        return UNKNOWN
    if diagnosis.upper() == 'N':
        return HEALTHY
    return PATHOLOGICAL


def load_speaker_groups(xlsx_path) -> dict[str, str]:
    """Speaker ID (lower case, e.g. 'sj5001') -> group."""
    rows = read_xlsx(xlsx_path)
    header = {text.strip().lower(): column for column, text in rows[0].items()}
    id_col, diag_col = header['participant id'], header['diagnosis']
    groups = {}
    for row in rows[1:]:
        speaker = row.get(id_col, '').strip().lower()
        if speaker:
            groups[speaker] = diagnosis_to_group(row.get(diag_col, ''))
    return groups


def speaker_group(speaker_groups: dict[str, str], speaker: str) -> str:
    """Group of one manifest speaker. Manifest IDs mix cases (Sj5001, SJ5002), so match in lower case."""
    return speaker_groups.get(speaker.strip().lower(), UNKNOWN)


if __name__ == '__main__':
    manifest = Path(sys.argv[1])
    groups = load_speaker_groups(default_demographics(manifest))
    speakers, clips, snrs = defaultdict(set), defaultdict(int), defaultdict(list)
    for line in manifest.read_text().splitlines():
        if line.strip():
            item = json.loads(line)
            g = speaker_group(groups, item['speaker'])
            speakers[g].add(item['speaker'])
            clips[g] += 1
            snrs[g].append(float(item['snr']))
    print(f'{"group":<13} {"speakers":>8} {"clips":>6} {"mean input SNR (dB)":>20}')
    for g in GROUPS:
        mean_snr = sum(snrs[g]) / len(snrs[g]) if snrs[g] else float('nan')
        print(f'{g:<13} {len(speakers[g]):>8} {clips[g]:>6} {mean_snr:>20.2f}')
