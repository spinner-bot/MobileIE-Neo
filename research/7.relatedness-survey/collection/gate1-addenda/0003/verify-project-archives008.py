"""Verify completed Gate1 project originals without extraction or execution."""
import datetime
import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath
from zoneinfo import ZoneInfo

A = Path(__file__).resolve().parent
B = A.parents[2]


def main():
    trees = json.loads((A / 'round2-project-trees007.json').read_text())
    jobs = json.loads((A / 'round2-project-archive-jobs008.json').read_text())
    for job in jobs:
        if 'repository' not in job:
            continue
        receipt_path = B / 'collection/receipts' / (job['label'] + '.json')
        output = A / (job['label'] + '-integrity.json')
        if not receipt_path.exists():
            print('pending', job['repository'])
            continue
        receipt = json.loads(receipt_path.read_text())
        if not receipt.get('complete') or receipt['status'] != 'success':
            print('not_complete', job['repository'], receipt['status'])
            continue
        original = B / receipt['archive_path']
        data = original.read_bytes()
        assert len(data) == receipt['bytes']
        assert hashlib.sha256(data).hexdigest() == receipt['sha256']
        if output.exists():
            old = json.loads(output.read_text())
            assert old['archive_sha256'] == receipt['sha256']
            assert old['cutoff_commit'] == job['cutoff_commit']
            print('verified_manifest_reused', job['repository'])
            continue
        tree = next(x for x in trees if x['repository'] == job['repository'])
        listing = json.loads(tree['response']['structuredContent']['content'])
        assert listing['truncated'] is False
        expected = {x['path']: x for x in listing['tree'] if x['type'] == 'blob'}
        rows = []
        with zipfile.ZipFile(original) as archive:
            assert archive.testzip() is None
            names = [x.filename for x in archive.infolist() if not x.is_dir()]
            assert len({PurePosixPath(x).parts[0] for x in names}) == 1
            for name in names:
                path = PurePosixPath(name)
                assert not path.is_absolute() and '..' not in path.parts
                relative = '/'.join(path.parts[1:])
                assert relative in expected
                blob = archive.read(name)
                git_hash = hashlib.sha1(
                    b'blob ' + str(len(blob)).encode() + b'\0' + blob).hexdigest()
                assert git_hash == expected[relative]['sha']
                assert len(blob) == expected[relative]['size']
                rows.append(dict(path=relative, bytes=len(blob),
                    git_mode=expected[relative]['mode'], git_blob_sha1=git_hash,
                    sha256=hashlib.sha256(blob).hexdigest()))
        assert {x['path'] for x in rows} == set(expected)
        record = dict(at=datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
            repository=job['repository'], cutoff_commit=job['cutoff_commit'],
            receipt=str(receipt_path.relative_to(B)), archive_sha256=receipt['sha256'],
            archive_bytes=len(data), archive_crc_all_members_valid=True,
            all_git_blobs_present_and_verified=True, files=len(rows),
            uncompressed_bytes=sum(x['bytes'] for x in rows),
            scope='Acquisition/integrity only; no extraction, research imports, '
                  'binary/model loading, execution, or Gate2', rows=rows)
        output.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
        print('verified', job['repository'], len(rows))


if __name__ == '__main__':
    main()
