"""Reconcile the fourth addendum's final discovery round, without executing sources."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import re

B = Path(__file__).resolve().parents[3]
D = Path(__file__).resolve().parent
at = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
if (D / 'round4-academic-final022.json').exists():
    at = json.loads((D / 'round4-academic-final022.json').read_text())['at']


def read(p):
    return json.loads(p.read_text())


def write(name, obj):
    p = D / name
    if p.exists():
        assert read(p) == obj, p
        return
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def receipt(label):
    r = read(B / 'collection/receipts' / (label + '.json'))
    assert r['status'] == 'success' and r['complete']
    raw = (B / r['archive_path']).read_bytes()
    assert len(raw) == r['bytes']
    assert hashlib.sha256(raw).hexdigest() == r['sha256']
    return r, raw


tools = read(D / 'round4-tool-results018.json')['results']
assert all(x['status'] == 'fulfilled' and not x['value'].get('isError') for x in tools)
old_academic = read(D / 'round2-academic-final014.json')
old_map = {x['id']: x for x in old_academic['rows']}
_, raw = receipt('g1a4-r4-openalex-citing018')
oa = json.loads(raw)
assert oa['meta']['next_cursor'] is None
assert len(oa['results']) == oa['meta']['count'] == 46
arows = []
for x in oa['results']:
    old = old_map[x['id']]
    norm = lambda t: ''.join(c.casefold() for c in t if c.isalnum())
    assert norm(x['title']) == norm(old['title'])
    arows.append(dict(old, current_title=x['title'], current_date=x.get('publication_date')))
receipt('g1a4-r4-crossref-anchor018')
write('round4-academic-final022.json', {
    'at': at, 'OpenAlex_raw': 46, 'old_unique_bindings': 45,
    'postcutoff': 1, 'next_cursor': None, 'rows': arows,
    'Crossref': 'DOI-anchor response only; citation count is not a citing-paper list',
    'new_eligible_resources': 0, 'pending': [],
    'evidence': ['collection/receipts/g1a4-r4-openalex-citing018.json',
                 'collection/receipts/g1a4-r4-crossref-anchor018.json'],
})

old_repos = read(B / 'collection/gate1-addenda/0003/round2-repository-final-dispositions007.json')['rows']
repo_map = {x['repository'].casefold(): x for x in old_repos}
repos = tools[1]['value']['structuredContent']['repositories']
assert len(repos) == len({x['repository_full_name'].casefold() for x in repos}) == 32
rrows = []
for x in repos:
    old = repo_map[x['repository_full_name'].casefold()]
    rrows.append({'repository': x['repository_full_name'], 'current_repository_id': x['id'],
                  'inherited_disposition': old,
                  'evidence': 'collection/gate1-addenda/0003/round2-repository-final-dispositions007.json'})

hits = json.loads(tools[2]['value']['structuredContent']['content'])
assert hits['total_count'] == len(hits['items']) == 2 and not hits['incomplete_results']
crows = []
for x in hits['items']:
    r, raw = receipt('g1a4-r4-go-context-' + x['sha'][:16])
    blob = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
    assert blob == x['sha']
    lines = raw.decode().splitlines()
    names = sorted(set(re.findall(r'\w*MobileIE\w*', raw.decode())))
    assert {n.split('__')[0] for n in names} == {'WeiboMobileIE'}
    crows.append({'repository': x['repository']['full_name'], 'path': x['path'],
                  'url': x['html_url'], 'git_blob': blob, 'bytes': len(raw),
                  'sha256': r['sha256'], 'all_matching_symbols': names,
                  'all_matching_lines': [{'line': i, 'text': t} for i,t in enumerate(lines,1) if 'MobileIE' in t],
                  'disposition': 'Weibo mobile-site video extractor class homonym, not MobileIE image enhancement',
                  'scope_limit': 'All matching contexts in these two pinned files; not an absence claim over the whole repository.'})
write('round4-code-final022.json', {
    'at': at, 'repository_query': 'MobileIE in:name fork:true', 'repository_returned': 32,
    'repository_total_count': None, 'repository_pagination': '32 returned with per_page100; connector omits total_count/timestamps',
    'repository_rows': rrows,
    'inheritance_limit': 'Exact repository identity and previously pinned fork/education/self-project dispositions inherited. No claim that every current branch/version is unchanged.',
    'code_query': 'MobileIE language:Go -repo:spinner-bot/MobileIE-Neo',
    'code_total_count': 2, 'incomplete_results': False, 'code_rows': crows,
    'limits': 'Search defaults, visibility, indexing and file-size restrictions remain; no account or full-internet completeness claim.',
    'new_eligible_resources': 0, 'pending': [],
})

_, hyper = receipt('g1a4-r4-hyperai-lolv2-context020')
decoded = hyper.decode()
for _ in range(3):
    decoded = decoded.replace('\\"', '"').replace('\\\\', '\\')
start = decoded.index('{"method_id":"MobileIE"')
entry, _ = json.JSONDecoder().raw_decode(decoded[start:])
assert entry['paper_id'] == 'iccv__2025__Yan_MobileIE_An_Extremely_Lightweight_and_Effective_ConvNet_for_Real-Time_Image_ICCV_2025_paper'
_, daily = receipt('g1a4-r4-jasper-arxivdaily-context021')
daily = daily.decode()
pos = daily.index('2507.01838')
daily_context = daily[max(0,pos-1200):pos+1200]
assert 'MobileIE' in daily_context
write('round4-web-context022.json', {
    'at': at, 'hyperai': {'receipt': 'collection/receipts/g1a4-r4-hyperai-lolv2-context020.json',
        'entry': entry, 'disposition': 'Paper-attributed benchmark-index metadata; seed-paper/propagation source alias (MIE-0001/MIE-0069)',
        'limit': 'No independent implementation, rerun, validation or hardware measurement is established by this metadata.'},
    'jasper': {'receipt': 'collection/receipts/g1a4-r4-jasper-arxivdaily-context021.json',
        'context_html': daily_context,
        'disposition': 'Automated arxiv digest entry for the exact seed arxiv2507.01838, not a new implementation or citing paper',
        'resource_bindings': ['MIE-0001']},
})

wrows = read(D / 'round4-web-heading-ledger019.json')
assert len(wrows) == 31
mapping = {13:['MIE-0020'],15:['MIE-0033'],18:['MIE-0002'],22:['MIE-0001','MIE-0069'],23:['MIE-0002'],26:['MIE-0069','MIE-0001'],28:['MIE-0031']}
for x in wrows:
    n = x['number']
    x['disposition'] = 'existing-seed-paper-publication-index-or-propagation'
    x['resource_bindings'] = mapping.get(n,['MIE-0001'])
    x['evidence'] = 'catalog/index-v4.json'
    if n in (22,24):
        x['disposition'] = 'paper-attributed-ranking-metadata' if n==22 else 'automated-seed-arxiv-digest'
        x['evidence'] = 'collection/gate1-addenda/0004/round4-web-context022.json'
    if n in (29,31):
        x['disposition'] = 'same-existing-addendum4-patent-identity-language-alias'
        x['resource_bindings'] = ['addendum4-other-patent-cn121121758a']
        x['evidence'] = 'collection/gate1-addenda/0004/patent-scope-disposition013.md'
write('round4-web-final022.json', {'at':at,'headings':31,'rows':wrows,'new_eligible_resources':0,'pending':[]})
write('round4-review022.json', {
    'round':4,'reviewed_at':at,'kind':'Second consecutive completed zero-new independent round after R2 patent addition',
    'new_eligible_count':0,'new_eligible_resources':[],'pending':[],'zero_new_streak':2,
    'temporary_candidate_count':2,'provisional_count':134,'active_indexed_count':132,
    'evidence':{'academic':'round4-academic-final022.json','code':'round4-code-final022.json','web':'round4-web-final022.json'},
    'independence':'R3 S2 versus R4 OpenAlex/Crossref; R3 Python-torch/Swift versus R4 name/fork and Go; separate exact-arxiv/video, Chinese temporal and architecture-patent query families. R3 review completed before R4 plan/search.',
    'gate1_passed':False,'advance_allowed':False,
    'next':'Final source/job integrity audit and formal Gate1 review, then evidence freeze and post-pass catalog allocation.',
})
status = read(D/'status.json')
status.update(status='round4_zero_new_complete_streak2_pending_final_review',updated_at=at,zero_new_streak=2,
              pending=['Final source/job audit and formal Gate1 review/freeze','Post-pass scoring/static indexing and remaining-queue activation'])
(D/'status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'round4':'zero new, zero pending','streak':2,'active_count':132,'temporary':2}))
