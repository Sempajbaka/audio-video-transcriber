import json, urllib.parse, urllib.request
API = 'https://commons.wikimedia.org/w/api.php'
UA = {'User-Agent': 'transcriber-test/0.1 (local dev)'}

def api(p):
    p = dict(p, format='json')
    req = urllib.request.Request(API + '?' + urllib.parse.urlencode(p), headers=UA)
    return json.loads(urllib.request.urlopen(req, timeout=60).read().decode())

for cat in ['Spoken Wikipedia (Russian)', 'Spoken Wikipedia Russian', 'Spoken Wikipedia',
            'Russian Spoken Wikipedia', 'Spoken Wikipedia ru', 'Audio files of Russian language']:
    try:
        r = api({'action': 'query', 'list': 'categorymembers', 'cmtitle': 'Category:' + cat,
                 'cmtype': 'file', 'cmlimit': '5'})
        print(cat, '->', len(r['query']['categorymembers']))
    except Exception as e:
        print(cat, 'ERR', e)

r = api({'action': 'query', 'list': 'search',
         'srsearch': 'Spoken Wikipedia Russian filetype:audio', 'srlimit': '8', 'srnamespace': '6'})
print('--- search:')
for hit in r['query']['search'][:8]:
    print(hit['title'])
