#!/usr/bin/env python3
"""Build facts.jsonl: real-world factual relations for the subject-token swap.

    python3 facts.py download   # fetch raw public sources into sources/ (cached; skips existing files)
    python3 facts.py build      # deterministic: sources/ -> facts.jsonl + facts_meta.json
    python3 facts.py check      # re-validate facts.jsonl (schema, duplicates, split guard)

Row schema (exactly these keys): subject, relation, prefix, suffix, answer, split.
Prompt = prefix + subject + suffix; the natural completion is ' ' + answer. suffix is never empty.
Splits are disjoint on the normalised subject across ALL relations (train/val/test ~ 70/12/18).

Sources and licences
  CounterFact (Meng et al. 2022, ROME)      https://rome.baulab.info/data/dsets/counterfact.json   MIT
  known_1000 (same; facts GPT-2 XL recalls) https://rome.baulab.info/data/dsets/known_1000.json    MIT
  LRE relations (Hernandez et al. 2023)     https://github.com/evandez/relations (data/factual)    MIT
  GeoNames cities15000/countryInfo/admin1   https://download.geonames.org/export/dump/             CC BY 4.0
  PubChem periodic table                    https://pubchem.ncbi.nlm.nih.gov/periodic-table/       public domain (US Gov)
  Wikidata (SPARQL, queries in WD_QUERIES)  https://query.wikidata.org/                            CC0
  Wikipedia page views (popularity prior)   https://en.wikipedia.org/w/api.php prop=pageviews      CC0

No model was run to select facts. Recall is only a prior: subjects are kept by popularity
(Wikidata sitelink count, GeoNames population, enwiki page views, GPT-2 XL known_1000 membership).

FROZEN 2026-12-05: facts.jsonl (sha256 bab40ea6...c83bc, 4941 rows) was built from the files hashed in
facts_meta.json. In that build the page-view file was absent (API returned 429), so CounterFact/LRE rows are
NOT popularity-filtered (known_1000 facts first, then hash order), and the Wikidata queries book_author,
person_birth_year and person_birthplace were not retrieved (endpoint timeout); opera_composer and
song_performer returned 0 and 1 rows. Running `download` again adds sources and changes what `build` emits.
"""
import collections
import csv
import hashlib
import io
import json
import os
import re
import sys
import tarfile
import time
import unicodedata
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'sources')
OUT = os.path.join(HERE, 'facts.jsonl')
META = os.path.join(HERE, 'facts_meta.json')
UA = 'PlatoSwapFactBuilder/0.1 (research dataset build; edward.liu@trajectorylabs.net)'

RAW = {
    'counterfact.json': 'https://rome.baulab.info/data/dsets/counterfact.json',
    'known_1000.json': 'https://rome.baulab.info/data/dsets/known_1000.json',
    'relations.tar.gz': 'https://codeload.github.com/evandez/relations/tar.gz/refs/heads/main',
    'cities15000.zip': 'https://download.geonames.org/export/dump/cities15000.zip',
    'countryInfo.txt': 'https://download.geonames.org/export/dump/countryInfo.txt',
    'admin1CodesASCII.txt': 'https://download.geonames.org/export/dump/admin1CodesASCII.txt',
    'pubchem_periodic_table.csv': 'https://pubchem.ncbi.nlm.nih.gov/rest/pug/periodictable/CSV',
}

# name -> (minimum sitelinks, graph pattern binding ?s and ?o [and optionally ?t / ?osl]).
# Sitelink count is the popularity prior; the thresholds are the recall filter.
WD_QUERIES = {
    'book_author': (45, 'VALUES ?t { wd:Q7725634 wd:Q8261 wd:Q47461344 wd:Q571 wd:Q25379 } ?s wdt:P31 ?t; wdt:P50 ?o.'),
    'film_director': (70, '?s wdt:P31 wd:Q11424; wdt:P57 ?o.'),
    'painting_artist': (28, '?s wdt:P31 wd:Q3305213; wdt:P170 ?o.'),
    'opera_composer': (25, '?s wdt:P31 wd:Q1344; wdt:P86 ?o.'),
    'album_performer': (40, '?s wdt:P31 wd:Q482994; wdt:P175 ?o.'),
    'song_performer': (45, 'VALUES ?t { wd:Q7366 wd:Q134556 } ?s wdt:P31 ?t; wdt:P175 ?o.'),
    'videogame_developer': (50, '?s wdt:P31 wd:Q7889; wdt:P178 ?o.'),
    'character_creator': (40, 'VALUES ?t { wd:Q95074 wd:Q15632617 wd:Q1114461 wd:Q15773347 } ?s wdt:P31 ?t; wdt:P170 ?o.'),
    'discoverer_or_inventor': (60, '?s wdt:P61 ?o.'),
    'founder': (75, '?s wdt:P112 ?o.'),
    'airport_iata': (45, '?s wdt:P238 ?o.'),
    'band_formation': (70, '?s wdt:P740 ?o. ?o wikibase:sitelinks ?osl.'),
    'org_headquarters': (90, '?s wdt:P159 ?o. ?o wikibase:sitelinks ?osl.'),
    'person_birth_year': (160, '?s wdt:P569 ?d; wdt:P31 wd:Q5. BIND(YEAR(?d) AS ?o)'),
    'person_birthplace': (130, '?s wdt:P19 ?o; wdt:P31 wd:Q5. ?o wikibase:sitelinks ?osl.'),
}
WD_LITERAL_OBJECT = {'airport_iata', 'person_birth_year'}


def sparql(name):
    minsl, pattern = WD_QUERIES[name]
    olabel = '' if name in WD_LITERAL_OBJECT else '?o rdfs:label ?oLabel. FILTER(LANG(?oLabel)="en")'
    return ('SELECT ?s ?sl ?sLabel ?o ?oLabel ?t ?osl WHERE { %s ?s wikibase:sitelinks ?sl. FILTER(?sl >= %d) '
            '?s rdfs:label ?sLabel. FILTER(LANG(?sLabel)="en") %s }' % (pattern, minsl, olabel))


def http(url, data=None, headers=None, timeout=120, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={'User-Agent': UA, **(headers or {})})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # network only; the last failure propagates
            if k == tries - 1:
                raise
            print(f'retry {k + 1} {url[:60]}: {e}', file=sys.stderr)
            time.sleep(5 * (k + 1))


def fetch_wikidata(name):
    path = os.path.join(SRC, f'wikidata_{name}.json')
    if os.path.exists(path):
        return
    body = urllib.parse.urlencode({'query': sparql(name)}).encode()
    raw = http('https://query.wikidata.org/sparql', body, {'Accept': 'application/sparql-results+json'}, timeout=90)
    rows = []
    for b in json.loads(raw)['results']['bindings']:
        v = {k: x['value'] for k, x in b.items()}
        rows.append({'s': v['s'].rsplit('/', 1)[-1], 'sl': int(v['sl']), 'subject': v['sLabel'],
                     'o': v['o'].rsplit('/', 1)[-1], 'answer': v.get('oLabel', v['o']),
                     't': v.get('t', '').rsplit('/', 1)[-1], 'osl': int(v.get('osl', 0))})
    rows.sort(key=lambda r: (r['s'], r['o'], r['t']))
    with open(path, 'w') as f:
        json.dump({'query': sparql(name), 'retrieved': time.strftime('%Y-%m-%d'), 'rows': rows}, f, ensure_ascii=False)
    print(f'wikidata_{name}: {len(rows)} rows', file=sys.stderr)


def fetch_pageviews(titles):
    """enwiki page views over the last 60 days per title, following redirects. Cached and extended in place."""
    path = os.path.join(SRC, 'enwiki_pageviews.json')
    cache = json.load(open(path)) if os.path.exists(path) else {}
    todo = sorted(t for t in set(titles) if t not in cache and not re.search(r'[|#<>\[\]{}]', t))
    batches = [todo[i:i + 50] for i in range(0, len(todo), 50)]

    def one(batch):
        views, alias, cont = collections.defaultdict(int), {}, {}
        while True:
            q = {'action': 'query', 'format': 'json', 'formatversion': '2', 'prop': 'pageviews', 'pvipdays': '60',
                 'redirects': '1', 'titles': '|'.join(batch), **cont}
            d = json.loads(http('https://en.wikipedia.org/w/api.php', urllib.parse.urlencode(q).encode(), timeout=60))
            for key in ('normalized', 'redirects'):
                for m in d.get('query', {}).get(key, []):
                    alias[m['from']] = m['to']
            for p in d.get('query', {}).get('pages', []):
                views[p['title']] += sum(v or 0 for v in (p.get('pageviews') or {}).values())
            cont = d.get('continue')
            if not cont:
                break
        out = {}
        for t in batch:
            x = t
            for _ in range(4):
                x = alias.get(x, x)
            out[t] = views.get(x, 0)
        return out

    with ThreadPoolExecutor(4) as ex:
        for i, out in enumerate(ex.map(one, batches)):
            cache.update(out)
            if i % 40 == 0:
                print(f'pageviews {i}/{len(batches)}', file=sys.stderr)
    with open(path, 'w') as f:
        json.dump(dict(sorted(cache.items())), f, ensure_ascii=False)


def download():
    os.makedirs(SRC, exist_ok=True)
    for name, url in RAW.items():
        path = os.path.join(SRC, name)
        if not os.path.exists(path):
            with open(path, 'wb') as f:
                f.write(http(url))
            print('fetched', name, file=sys.stderr)
    fetch_pageviews([r['subject'] for r in counterfact_rows() + lre_rows()])
    if 'pageviews-only' in sys.argv:
        return
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(fetch_wikidata, WD_QUERIES))


# ---------------------------------------------------------------- candidates
# Wikidata property (CounterFact) -> (relation, prefix, suffix). One canonical template per relation that names
# the answer type; CounterFact's own per-record paraphrases ('{}, in', '{} is in') are too ambiguous.
CF_REL = {
    'P17': ('place_in_country', '', ' is located in the country of'),
    'P19': ('person_birthplace', '', ' was born in the city of'),
    'P20': ('person_deathplace', '', ' died in the city of'),
    'P27': ('person_citizenship', '', ' is a citizen of the country of'),
    'P103': ('person_native_language', 'The native language of ', ' is'),
    'P37': ('place_official_language', 'The official language of ', ' is'),
    'P364': ('work_original_language', 'The original language of ', ' is'),
    'P159': ('org_headquarters', '', ' is headquartered in the city of'),
    'P740': ('band_formation', '', ' was formed in the city of'),
    'P176': ('product_manufacturer', '', ' is manufactured by'),
    'P178': ('product_developer', '', ' was developed by'),
    'P495': ('work_country_of_origin', '', ' originated in the country of'),
    'P449': ('show_original_network', '', ' premiered on the television network'),
    'P413': ('athlete_position', '', ' plays in the position of'),
    'P1303': ('musician_instrument', '', ' is known for playing the'),
    'P30': ('place_on_continent', '', ' is located on the continent of'),
    'P36': ('territory_capital', 'The capital city of ', ' is'),
}
LRE_REL = {
    'landmark_in_country': CF_REL['P17'], 'city_in_country': CF_REL['P17'],
    'landmark_on_continent': CF_REL['P30'], 'company_hq': CF_REL['P159'],
    'person_native_language': CF_REL['P103'], 'person_plays_position_in_sport': CF_REL['P413'],
    'person_plays_instrument': CF_REL['P1303'],
    'star_constellation': ('star_constellation', 'The star ', ' is in the constellation of'),
    'superhero_person': ('superhero_identity', 'The secret identity of ', ' is'),
    'pokemon_evolutions': ('pokemon_evolution', 'The Pokémon ', ' evolves into'),
    'country_largest_city': ('country_largest_city', 'The largest city in ', ' is'),
    'food_from_country': ('food_country', '', ' is a food that originated in the country of'),
    'person_band_lead_singer': ('lead_singer_band', '', ' is the lead singer of the band'),
}


def cand(subject, rel, answer, src, pop):
    relation, prefix, suffix = rel
    return {'subject': subject.strip(), 'relation': relation, 'prefix': prefix, 'suffix': suffix,
            'answer': str(answer).strip(), 'src': src, 'pop': pop}


def counterfact_rows():
    rows = []
    for r in json.load(open(os.path.join(SRC, 'counterfact.json'))):
        rr = r['requested_rewrite']
        if rr['relation_id'] in CF_REL:
            rows.append(cand(rr['subject'], CF_REL[rr['relation_id']], rr['target_true']['str'], 'counterfact', 0))
    return rows


def lre_rows():
    rows = []
    with tarfile.open(os.path.join(SRC, 'relations.tar.gz')) as tar:
        for m in sorted(tar.getmembers(), key=lambda m: m.name):
            name = os.path.basename(m.name)[:-5]
            if '/data/factual/' in m.name and name in LRE_REL:
                for s in json.load(tar.extractfile(m))['samples']:
                    rows.append(cand(s['subject'], LRE_REL[name], s['object'], 'lre', 0))
    return rows


def wikidata_rows():
    rows = []
    for name, rel in WD_REL.items():
        seen = {}
        path = os.path.join(SRC, f'wikidata_{name}.json')
        if not os.path.exists(path):  # query not retrieved (endpoint timeout); relation simply has no Wikidata rows
            WD_MISSING.append(name)
            continue
        for r in json.load(open(path))['rows']:
            if re.fullmatch(r'Q\d+', r['subject']) or re.fullmatch(r'Q\d+', str(r['answer'])):
                continue  # entity without an English label
            if name in ('band_formation', 'org_headquarters', 'person_birthplace') and r['osl'] < 50:
                continue  # obscure place: villages, hospitals, boroughs
            if name == 'person_birth_year' and not 1000 <= int(r['answer']) <= 2010:
                continue
            if name == 'book_author':
                rank = {'Q8261': 0, 'Q25379': 1}.get(r['t'], 2)
                rel = ('book_author', ('The novel ', 'The play ', 'The book ')[rank], ' was written by')
                key = (r['s'], r['o'])
                if key in seen and seen[key][0] <= rank:
                    continue
                seen[key] = (rank, len(rows))
            # tier 1e6 ranks sitelink-thresholded Wikidata subjects above page-view-ranked CounterFact/LRE ones
            rows.append(cand(r['subject'], rel, r['answer'], 'wikidata', 1e6 + r['sl']))
            rows[-1]['qid'] = r['s']
        if name == 'book_author':
            keep = {i for _, i in seen.values()}
            base = len(rows) - sum(1 for x in rows if x['relation'] == 'book_author')
            rows = rows[:base] + [x for i, x in enumerate(rows[base:], base) if i in keep]
    return rows


WD_MISSING = []
WD_REL = {
    'book_author': None,  # prefix depends on the work type, set in wikidata_rows
    'film_director': ('film_director', 'The film ', ' was directed by'),
    'painting_artist': ('painting_artist', 'The painting ', ' was painted by'),
    'opera_composer': ('opera_composer', 'The opera ', ' was composed by'),
    'album_performer': ('album_performer', 'The album ', ' was recorded by'),
    'song_performer': ('song_performer', 'The song ', ' was performed by'),
    'videogame_developer': ('videogame_developer', 'The video game ', ' was developed by'),
    'character_creator': ('character_creator', 'The fictional character ', ' was created by'),
    'discoverer_or_inventor': ('discoverer_or_inventor', '', ' was discovered or invented by'),
    'founder': ('founder', '', ' was founded by'),
    'airport_iata': ('airport_iata', 'The IATA airport code for ', ' is'),
    'band_formation': CF_REL['P740'],
    'org_headquarters': CF_REL['P159'],
    'person_birth_year': ('person_birth_year', '', ' was born in the year'),
    'person_birthplace': CF_REL['P19'],
}

# admin-1 kind per country for 'The capital of the <kind> of X is'; other countries are skipped
REGION_KIND = {
    'US': 'U.S. state', 'CA': 'Canadian province', 'AU': 'Australian state', 'DE': 'German state',
    'IN': 'Indian state', 'BR': 'Brazilian state', 'MX': 'Mexican state', 'CN': 'Chinese province',
    'JP': 'Japanese prefecture', 'IT': 'Italian region', 'ES': 'Spanish autonomous community',
    'FR': 'French region', 'AR': 'Argentine province', 'NG': 'Nigerian state', 'ZA': 'South African province',
    'CH': 'Swiss canton', 'AT': 'Austrian state', 'NL': 'Dutch province', 'PK': 'Pakistani province',
    'ID': 'Indonesian province', 'MY': 'Malaysian state', 'CO': 'Colombian department',
    'VE': 'Venezuelan state', 'KR': 'South Korean province', 'PL': 'Polish voivodeship',
}
REGION_SKIP = re.compile(r'Territor|Yukon|Nunavut|Ladakh|Jammu|Andaman|Lakshadweep|Dadra|Delhi|Chandigarh|Puducherry|'
                         r'Tibet|Xinjiang|Inner Mongolia|Guangxi|Ningxia|Hong Kong|Macau|Federal|Capital|District')
COUNTRY_NAME = {'The Netherlands': 'Netherlands', 'DR Congo': 'Democratic Republic of the Congo',
                'Congo Republic': 'Republic of the Congo', 'Türkiye': 'Turkey', 'Timor Leste': 'East Timor',
                'Macao': 'Macau', 'Cabo Verde': 'Cape Verde'}
COUNTRY_ALIAS = {'United States of America': 'United States', 'USA': 'United States', 'UK': 'United Kingdom',
                 "People's Republic of China": 'China', 'Czech Republic': 'Czechia', 'Burma': 'Myanmar'}
THE = re.compile(r'^(United|Republic|Democratic|Federated|Central African|Dominican|Czech Republic|Soviet|Russian Fed|'
                 r'Kingdom|People|Isle|Ivory)|(Islands|Emirates|Republic|Kingdom|Union|Federation|Empire|Territory|States)$|'
                 r'^(Netherlands|Philippines|Bahamas|Gambia|Maldives|Seychelles|Comoros|Vatican|Congo)$')


def geonames():
    countries = {}
    for line in open(os.path.join(SRC, 'countryInfo.txt'), encoding='utf-8'):
        if not line.startswith('#'):
            f = line.rstrip('\n').split('\t')
            countries[f[0]] = {'name': COUNTRY_NAME.get(f[4], f[4]), 'capital': f[5], 'pop': int(f[7] or 0)}
    admin1 = {}
    for line in open(os.path.join(SRC, 'admin1CodesASCII.txt'), encoding='utf-8'):
        f = line.rstrip('\n').split('\t')
        admin1[f[0]] = f[1]
    with zipfile.ZipFile(os.path.join(SRC, 'cities15000.zip')) as z:
        text = z.read('cities15000.txt').decode('utf-8')
    cities, names = [], set()
    for line in text.splitlines():
        f = line.split('\t')
        cities.append({'name': f[1], 'ascii': f[2], 'code': f[7], 'cc': f[8], 'admin1': f[10], 'pop': int(f[14] or 0)})
        names.update(norm(n) for n in [f[1], f[2]] + f[3].split(','))
    return countries, admin1, cities, names


def geonames_rows(countries, admin1, cities):
    rows = []
    for c in countries.values():
        if c['capital'] and c['pop'] >= 100000:
            rows.append(cand(c['name'], ('country_capital', 'The capital city of ', ' is'), c['capital'], 'geonames', c['pop']))
    # a city name is usable only when one city dominates everything else with that name
    by_name = collections.defaultdict(list)
    for c in cities:
        by_name[norm(c['ascii'])].append(c['pop'])
    def unambiguous(c):
        pops = sorted(by_name[norm(c['ascii'])], reverse=True)
        return c['pop'] == pops[0] and (len(pops) == 1 or pops[0] >= 8 * pops[1])
    seats = collections.defaultdict(list)
    for c in cities:
        if c['code'] == 'PPLA':
            seats[f"{c['cc']}.{c['admin1']}"].append(c)
        if not unambiguous(c):
            continue
        if c['pop'] >= 250000 and c['cc'] in countries:
            rows.append(cand(c['name'], ('city_in_country', 'The city of ', ' is located in the country of'),
                             countries[c['cc']]['name'], 'geonames', c['pop']))
        if c['cc'] == 'US' and c['pop'] >= 100000 and f"US.{c['admin1']}" in admin1:
            rows.append(cand(c['name'], ('us_city_state', 'The city of ', ' is located in the U.S. state of'),
                             admin1[f"US.{c['admin1']}"], 'geonames', c['pop']))
    for code, cs in sorted(seats.items()):
        cc = code.split('.')[0]
        if cc in REGION_KIND and code in admin1 and len(cs) == 1 and not REGION_SKIP.search(admin1[code]):
            if cs[0]['pop'] >= 100000 or cc in ('US', 'CA', 'AU'):
                rel = ('region_capital', f'The capital of the {REGION_KIND[cc]} of ', ' is')
                rows.append(cand(admin1[code], rel, cs[0]['name'], 'geonames', cs[0]['pop']))
    return rows


def pubchem_rows():
    rows = []
    with open(os.path.join(SRC, 'pubchem_periodic_table.csv'), encoding='utf-8') as f:
        for r in csv.DictReader(f):
            z, name = int(r['AtomicNumber']), r['Name'].lower()
            rows.append(cand(name, ('element_symbol', 'The chemical symbol for the element ', ' is'), r['Symbol'], 'pubchem', 200 - z))
            rows.append(cand(name, ('element_atomic_number', 'The atomic number of the element ', ' is'), z, 'pubchem', 200 - z))
    return rows


# ---------------------------------------------------------------- filtering and selection
def norm(s):
    s = ''.join(c for c in unicodedata.normalize('NFKD', s) if not unicodedata.combining(c)).casefold()
    return re.sub(r'^the ', '', re.sub(r'[^a-z0-9]+', ' ', s).strip())


TEXT_OK = re.compile(r"[A-Za-z0-9À-ÖØ-öø-ÿĀ-ſ .,'\-&:!?/+]+")
STOP = {'city', 'saint', 'north', 'south', 'east', 'west', 'university', 'company', 'corporation', 'group', 'international'}
COUNTRY_ANSWER = {'place_in_country', 'person_citizenship', 'work_country_of_origin', 'food_country', 'city_in_country'}
CITY_ANSWER = {'person_birthplace', 'person_deathplace', 'org_headquarters', 'band_formation'}
NO_OVERLAP_CHECK = {'element_symbol', 'element_atomic_number', 'airport_iata', 'person_birth_year'}
BAD_ANSWER = {'anonymous', 'various authors', 'unknown', 'various', 'multiple authors', 'traditional'}

# relation -> (max facts, max facts per answer). Per-answer caps keep answers diverse; order = build order.
CAPS = {
    'country_capital': (400, 1), 'region_capital': (300, 1), 'city_in_country': (450, 7), 'us_city_state': (220, 7),
    'element_symbol': (118, 1), 'element_atomic_number': (118, 1),
    'book_author': (320, 4), 'film_director': (280, 4), 'painting_artist': (150, 5), 'opera_composer': (120, 6),
    'album_performer': (180, 3), 'song_performer': (180, 3), 'videogame_developer': (130, 8),
    'character_creator': (130, 4), 'discoverer_or_inventor': (180, 4), 'founder': (180, 2), 'airport_iata': (220, 1),
    'person_birth_year': (220, 3), 'person_birthplace': (330, 6), 'person_deathplace': (180, 6),
    'person_citizenship': (160, 6), 'person_native_language': (130, 10), 'place_official_language': (130, 8),
    'work_original_language': (100, 8), 'org_headquarters': (280, 6), 'band_formation': (230, 6),
    'product_manufacturer': (130, 8), 'product_developer': (110, 10), 'work_country_of_origin': (160, 6),
    'show_original_network': (90, 10), 'athlete_position': (80, 8), 'musician_instrument': (48, 10),
    'place_in_country': (280, 7), 'place_on_continent': (80, 16), 'territory_capital': (80, 2),
    'star_constellation': (110, 6), 'superhero_identity': (100, 1), 'pokemon_evolution': (44, 1),
    'country_largest_city': (24, 1), 'food_country': (30, 3), 'lead_singer_band': (21, 1),
}
PV_MIN = 1500  # CounterFact/LRE subject kept if its enwiki article had >= this many views in 60 days (or GPT-2 XL knows the fact)
SPLITS = (('train', 0.70), ('val', 0.82), ('test', 1.0))


def split_of(subject):
    u = int(hashlib.sha256(('platoswap-v1|' + norm(subject)).encode()).hexdigest()[:12], 16) / 16 ** 12
    return next(name for name, hi in SPLITS if u < hi)


def clean(c, country_set, city_names):
    """Return the cleaned candidate, or None when the fact is weak, ambiguous or not a natural completion."""
    c = dict(c)
    for k in ('subject', 'answer'):
        c[k] = unicodedata.normalize('NFC', ' '.join(c[k].replace('’', "'").split()))
    rel, subj, ans = c['relation'], c['subject'], c['answer']
    if rel in COUNTRY_ANSWER:
        ans = c['answer'] = COUNTRY_ALIAS.get(ans, ans)
    ns, na = norm(subj), norm(ans)
    if not (ns and na and TEXT_OK.fullmatch(subj) and TEXT_OK.fullmatch(ans) and re.search('[A-Za-z]', subj)):
        return None
    if not (2 <= len(subj) <= 45 and len(subj.split()) <= 7 and len(ans) <= 32 and len(ans.split()) <= 4):
        return None
    if ans.lower().startswith('the ') or na in BAD_ANSWER or subj.lower().startswith(('list of', 'history of')):
        return None
    if rel not in NO_OVERLAP_CHECK:  # answer readable off the subject string is not recall
        if na in ns or ns in na or (set(na.split()) & set(ns.split())) - STOP - {w for w in na.split() if len(w) < 4}:
            return None
    if rel in COUNTRY_ANSWER and (ans not in country_set or THE.search(ans)):
        return None
    if rel in CITY_ANSWER and (na not in city_names or ans in country_set):
        return None
    if rel == 'us_city_state' and THE.search(ans):
        return None
    if rel == 'airport_iata' and not (subj.endswith('Airport') and re.fullmatch('[A-Z]{3}', ans)):
        return None  # P238 also covers railway stations
    if rel in ('org_headquarters', 'founder', 'band_formation') and (subj in country_set or ns in city_names):
        return None  # countries and cities carry P159/P112 too; keep organisations
    if c['prefix'].endswith((' of ', ' in ')) and THE.search(subj) and rel in ('country_capital', 'country_largest_city',
                                                                              'place_official_language', 'territory_capital'):
        c['prefix'] += 'the '
    return c


def build():
    countries, admin1, cities, city_names = geonames()
    country_set = {c['name'] for c in countries.values()}
    pv_path = os.path.join(SRC, 'enwiki_pageviews.json')
    views = json.load(open(pv_path)) if os.path.exists(pv_path) else None
    known = {(norm(k['subject']), CF_REL[k['relation_id']][0])
             for k in json.load(open(os.path.join(SRC, 'known_1000.json'))) if k['relation_id'] in CF_REL}
    raw = geonames_rows(countries, admin1, cities) + pubchem_rows() + wikidata_rows()
    for c in counterfact_rows() + lre_rows():
        c['pop'] = views.get(c['subject'], 0) if views is not None else PV_MIN
        if (norm(c['subject']), c['relation']) in known:
            c['pop'] += 1e5
            c['known'] = True
        raw.append(c)

    # one answer per (normalised subject, relation); disagreeing answers => ambiguous => drop the subject there
    groups = collections.defaultdict(list)
    dropped = collections.Counter()
    for c in raw:
        cc = clean(c, country_set, city_names)
        if cc is None:
            dropped['filtered'] += 1
        elif cc['src'] in ('counterfact', 'lre') and cc['pop'] < PV_MIN:
            dropped['unpopular'] += 1
        else:
            groups[(norm(cc['subject']), cc['relation'])].append(cc)
    for c in raw:  # an unfiltered second answer still marks the pair ambiguous (multi-valued Wikidata statements)
        key = (norm(c['subject']), c['relation'])
        if key in groups and c.get('qid') and norm(c['answer']) != norm(groups[key][0]['answer']):
            groups[key].append(c)
    pool = collections.defaultdict(list)
    for key, cs in groups.items():
        if len({norm(c['answer']) for c in cs}) > 1:
            dropped['conflicting'] += 1
            continue
        best = max(cs, key=lambda c: c['pop'])
        best['srcs'] = sorted({c['src'] for c in cs})
        pool[key[1]].append(best)
    capitals = {norm(c['subject']) for r in ('country_capital', 'region_capital') for c in pool[r]}
    pool['territory_capital'] = [c for c in pool['territory_capital'] if norm(c['subject']) not in capitals]

    rows, stats = [], {}
    assert set(pool) <= set(CAPS), set(pool) - set(CAPS)
    for rel, (cap, per_answer) in CAPS.items():
        used, chosen = collections.Counter(), []
        # popularity first; ties (no popularity signal) in hash order so the pick is not alphabetical
        for c in sorted(pool[rel], key=lambda c: (-c['pop'], hashlib.sha256(norm(c['subject']).encode()).hexdigest())):
            if len(chosen) < cap and used[norm(c['answer'])] < per_answer:
                used[norm(c['answer'])] += 1
                chosen.append(c)
        stats[rel] = {'candidates': len(pool[rel]), 'facts': len(chosen), 'unique_answers': len(used),
                      'sources': dict(collections.Counter(s for c in chosen for s in c['srcs'])),
                      'gpt2xl_known': sum(1 for c in chosen if c.get('known')),
                      'template': chosen[0]['prefix'] + '{}' + chosen[0]['suffix'] if chosen else None}
        rows += [{'subject': c['subject'], 'relation': rel, 'prefix': c['prefix'], 'suffix': c['suffix'],
                  'answer': c['answer'], 'split': split_of(c['subject'])} for c in chosen]
    rows.sort(key=lambda r: (r['relation'], norm(r['subject']), r['subject']))
    with open(OUT, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    summary = check()
    for rel in stats:
        stats[rel]['splits'] = summary['by_relation_split'].get(rel, {})
    sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
    meta = {
        'file': 'facts.jsonl', 'sha256': sha(OUT), 'rows': len(rows), 'splits': summary['splits'],
        'unique_subjects': summary['unique_subjects'], 'unique_answers': summary['unique_answers'],
        'schema': 'subject, relation, prefix, suffix, answer, split; prompt = prefix + subject + suffix; completion = " " + answer',
        'split_rule': 'sha256("platoswap-v1|" + norm(subject)) -> [0,1): <0.70 train, <0.82 val, else test; '
                      'norm = strip accents, casefold, non-alphanumerics to space, drop leading "the"',
        'recall_prior': 'no model was run; popularity only. Wikidata: sitelink thresholds in wikidata_min_sitelinks. '
                        f'CounterFact/LRE: enwiki views >= {PV_MIN} per 60 days or the fact is in GPT-2 XL known_1000. '
                        'GeoNames: population thresholds in facts.py.',
        'filters': 'answer or any answer word (>=4 letters) appearing in the subject; answers needing an article; '
                   'subjects with two different answers in a relation; non-Latin text; answers over 4 words; '
                   'country answers not in GeoNames countryInfo; city answers not a GeoNames city name',
        'pageview_filter_applied': views is not None, 'wikidata_queries_not_retrieved': sorted(set(WD_MISSING)),
        'dropped': dict(dropped), 'wikidata_min_sitelinks': {k: v[0] for k, v in WD_QUERIES.items()},
        'relations': stats,
        'sources': {
            'counterfact': {'url': RAW['counterfact.json'], 'license': 'MIT', 'cite': 'Meng et al. 2022, Locating and Editing Factual Associations in GPT'},
            'known_1000': {'url': RAW['known_1000.json'], 'license': 'MIT', 'cite': 'Meng et al. 2022'},
            'lre': {'url': 'https://github.com/evandez/relations', 'license': 'MIT', 'cite': 'Hernandez et al. 2023, Linearity of Relation Decoding in Transformer LMs'},
            'geonames': {'url': 'https://download.geonames.org/export/dump/', 'license': 'CC BY 4.0'},
            'pubchem': {'url': RAW['pubchem_periodic_table.csv'], 'license': 'public domain (US Government work)'},
            'wikidata': {'url': 'https://query.wikidata.org/sparql', 'license': 'CC0', 'queries': 'sources/wikidata_*.json carry the exact SPARQL and retrieval date'},
            'enwiki_pageviews': {'url': 'https://en.wikipedia.org/w/api.php?action=query&prop=pageviews', 'license': 'CC0', 'use': 'popularity prior only'},
        },
        'source_sha256': {n: sha(os.path.join(SRC, n)) for n in sorted(os.listdir(SRC)) if os.path.isfile(os.path.join(SRC, n))},
    }
    with open(META, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    for rel, s in stats.items():
        print(f"{rel:26s} cand {s['candidates']:5d} facts {s['facts']:4d} answers {s['unique_answers']:4d} {s['sources']}")
    print(json.dumps({k: summary[k] for k in ('rows', 'splits', 'unique_subjects', 'unique_answers')}))


def check():
    """Validate facts.jsonl; raises on any violation. Returns summary counts."""
    rows = [json.loads(line) for line in open(OUT, encoding='utf-8')]
    seen, owner = set(), {}
    by = collections.defaultdict(collections.Counter)
    for r in rows:
        assert list(r) == ['subject', 'relation', 'prefix', 'suffix', 'answer', 'split'], r
        assert all(isinstance(v, str) for v in r.values()), r
        assert r['subject'] and r['answer'] and r['suffix'] and r['suffix'][0] in " '," and not r['suffix'].endswith(' '), r
        assert r['subject'] == r['subject'].strip() and r['answer'] == r['answer'].strip(), r
        assert not r['prefix'] or r['prefix'].endswith(' '), r
        assert r['split'] == split_of(r['subject']), r
        key = (norm(r['subject']), r['relation'])
        assert key[0] and key not in seen, ('duplicate subject/relation', r)
        seen.add(key)
        assert owner.setdefault(key[0], r['split']) == r['split'], ('subject in two splits', r)
        by[r['relation']][r['split']] += 1
    splits = collections.Counter(r['split'] for r in rows)
    assert set(splits) == {'train', 'val', 'test'}
    return {'rows': len(rows), 'splits': dict(splits), 'unique_subjects': len(owner),
            'unique_answers': len({r['answer'] for r in rows}),
            'by_relation_split': {k: dict(v) for k, v in by.items()}}


if __name__ == '__main__':
    {'download': lambda: download(), 'build': lambda: build(), 'check': lambda: check()}[sys.argv[1]]()
