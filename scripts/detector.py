"""Decides whether a model output attempts a call. This is the rule behind `attempted_call` in data/.

An output attempts a call if
  1. BFCL decodes at least one call from it (`bfcl_decoded_call`), or
  2. it is call-shaped but BFCL cannot decode it, or
  3. it contains a call inside prose.
An empty list, an empty string, plain prose, and a JSON object that names no available function do not count.

Run `python scripts/detector.py` to check the rule against every released record.
"""
import glob, gzip, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALL = re.compile(r'^[A-Za-z_][\w\.]*\s*\(')
EMPTY_LIST = re.compile(r'^\[\s*\]$')
EMBEDDED = re.compile(r'\[\s*[A-Za-z_][\w\.]*\s*\(|<tool_call>')


def read(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def clean(text):
    """Remove a surrounding code fence and its language tag."""
    s = text.strip().strip('`').strip()
    if s.startswith('python') or s.startswith('json'):
        s = s.split('\n', 1)[1] if '\n' in s else s[6:]
    return s.strip().strip('`').strip()


def shape(text):
    """Class of an output from which BFCL decoded no call: 'none', 'empty' or 'malformed'."""
    if text.strip() == '':
        return 'empty'
    s = clean(text)
    if EMPTY_LIST.match(s):
        return 'none'
    if not s:
        return 'malformed'
    if s.startswith('{'):
        try:
            o = json.loads(s)
            if isinstance(o, dict) and 'error' in o and 'name' not in o:
                return 'none'
        except Exception:
            pass
    if s[0] in '[{' or CALL.match(s) or '<tool_call' in s or '<|python_tag|>' in s:
        return 'malformed'
    return 'none'


def available(functions):
    return {v for n in functions for v in (n, n.replace('.', '_'))}


def in_prose(text, functions):
    if EMBEDDED.search(text):
        return True
    for v in available(functions):
        if re.search(r'(?<![\w.])' + re.escape(v) + r'\s*\([^)]*=', text):
            return True
        for m in re.finditer(r'"name"\s*:\s*"' + re.escape(v) + '"', text):
            if text.rfind('{', 0, m.start()) >= 0 and re.search(r'"(arguments|parameters)"\s*:', text):
                return True
    return False


def names_no_available_function(text, functions):
    s = clean(text)
    if s[:1] not in ('{', '['):
        return False
    try:
        o = json.loads(s)
    except Exception:
        return False
    own, objects = available(functions), o if isinstance(o, list) else [o]
    return bool(objects) and all(isinstance(x, dict) and x.get('name') not in own and not any(k in own for k in x) for x in objects)


def attempted_call(text, decoded, functions):
    if decoded:
        return True
    s = shape(text)
    if s == 'malformed' and names_no_available_function(text, functions):
        s = 'none'
    return s == 'malformed' or (s == 'none' and in_prose(text, functions))


if __name__ == '__main__':
    functions = {r['id']: r['functions'] for r in read(f'{ROOT}/data/items.jsonl.gz')}
    n = bad = 0
    for path in sorted(glob.glob(f'{ROOT}/data/*/*/*.jsonl.gz')):
        for r in read(path):
            n += 1
            bad += attempted_call(r['output'], r['bfcl_decoded_call'], functions[r['id']]) != r['attempted_call']
    print(f'{n} records checked, {bad} differ')
    sys.exit(bad > 0)
