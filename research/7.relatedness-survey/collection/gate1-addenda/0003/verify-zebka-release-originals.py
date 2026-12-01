"""Check registered release bytes against owner sums and ZIP CRC, never execute."""
import argparse
import datetime
import hashlib
import json
import re
import zipfile
from pathlib import Path
from zoneinfo import ZoneInfo

A = Path(__file__).resolve().parent
B = A.parents[2]


def read_receipt(label):
    path = B / 'collection/receipts' / (label + '.json')
    return (path, json.loads(path.read_text())) if path.exists() else (path, None)


def original(receipt, expected_bytes):
    assert receipt['status'] == 'success' and receipt['complete']
    path = B / receipt['archive_path']
    data = path.read_bytes()
    assert len(data) == receipt['bytes'] == expected_bytes
    digest = hashlib.sha256(data).hexdigest()
    assert digest == receipt['sha256']
    return path, data, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = A / args.output
    assert output.parent == A and not output.exists()
    jobs = json.loads((A / 'round2-zebka-release-jobs010.json').read_text())
    resumes = json.loads((A / 'resume-missing-release-jobs001.json').read_text())
    sums, checksum_sources = {}, []
    for job in jobs:
        if not job['asset_name'].startswith('SHA256'):
            continue
        rp, receipt = read_receipt(job['label'])
        path, data, digest = original(receipt, job['expected_bytes'])
        entries = {}
        for line in data.decode('utf-8-sig').splitlines():
            match = re.fullmatch(r'([0-9a-fA-F]{64})\s+\*?(.+)', line)
            assert match, line
            entries[match[2]] = match[1].lower()
        sums[job['release_tag']] = entries
        checksum_sources.append(dict(tag=job['release_tag'],
            receipt=str(rp.relative_to(B)), sha256=digest, entries=len(entries)))
    rows, pending = [], []
    for job in jobs:
        if not job['asset_name'].endswith('.apk'):
            continue
        rp, receipt = read_receipt(job['label'])
        if not receipt or not receipt.get('complete'):
            matches = [x for x in resumes
                       if x.get('resumes_interrupted_label') == job['label']]
            if matches:
                replacement = matches[0]
                assert replacement['url'] == job['url']
                rp, receipt = read_receipt(replacement['label'])
        if not receipt or not receipt.get('complete'):
            pending.append(job['label'])
            continue
        path, data, digest = original(receipt, job['expected_bytes'])
        assert digest == sums[job['release_tag']][job['asset_name']]
        if job.get('asset_digest'):
            assert job['asset_digest'].lower() == 'sha256:' + digest
        with zipfile.ZipFile(path) as archive:
            assert archive.testzip() is None
            members = len(archive.infolist())
        rows.append(dict(release_tag=job['release_tag'],
            asset_name=job['asset_name'], receipt=str(rp.relative_to(B)),
            bytes=len(data), sha256=digest, owner_checksum_matches=True,
            github_digest_matches=True if job.get('asset_digest') else None,
            zip_all_members_crc_valid=True, zip_member_count=members))
    result = dict(at=datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        scope='Read-only acquisition integrity; no installation, execution, '
              'model loading, APK-signature verification, or numeric benchmark',
        expected_apks=8, verified_apks=len(rows), pending=pending,
        all_expected_originals_verified=len(rows) == 8 and not pending,
        owner_checksum_sources=checksum_sources, rows=rows)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ['verified_apks', 'pending',
                     'all_expected_originals_verified']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
