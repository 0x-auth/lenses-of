"""
Your words from fabric-of.json, cast into three streams that correspond to the
chain + stream duality the Darmiyan paper is about:

  1. REGISTRATION (invertible): the OIO byte-encoding of every message, so each
     message carries its own provable identity.
  2. MEANING (continuous): TF-IDF + TruncatedSVD embedding, 128-dim semantic vector
     per message. LSA-style, local-compute, no transformer required.
  3. TRAJECTORY (temporal): the sequence of embeddings over time, projected to 2D
     for viewing and to 1D (first principal direction) for the five lenses to run on.

Produces:
  words_of_space.csv     — per-message (ts, char_count, oio_preview, text_preview)
  words_of_space.json    — full (ts, text, oio, embedding_128) for every user msg
  trajectory_2d.csv      — (ts, x, y) for plotting
  lens_signature.txt     — the five lenses on the 1D trajectory
"""
import json, os, hashlib
from datetime import datetime
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


OUT = Path(__file__).parent / 'words_of_space'
OUT.mkdir(exist_ok=True)


def oio(s: str) -> str:
    """The encoder from oi0-ei/between.html, verbatim:
       UTF-8 bytes of a string -> 8-bit binary strings -> 0 to O, 1 to I -> joined with 0.
       Fully invertible."""
    return '0'.join(
        format(b, '08b').translate(str.maketrans('01', 'OI'))
        for b in s.encode('utf-8')
    )


def extract_user_messages(path: str):
    with open(path) as f:
        d = json.load(f)
    out = []
    for m in d:
        if m.get('role') != 'user':
            continue
        c = m.get('contents', '')
        if isinstance(c, list):
            parts = []
            for item in c:
                if isinstance(item, dict):
                    t = item.get('text') or item.get('content')
                    if t:
                        parts.append(str(t))
                else:
                    parts.append(str(item))
            text = ' '.join(parts)
        else:
            text = str(c)
        if not text.strip():
            continue
        ts = m.get('created_at')
        try:
            ts_s = datetime.fromisoformat(str(ts).replace(' ', 'T')).timestamp()
        except Exception:
            continue
        out.append({'ts': ts_s, 'ts_str': str(ts), 'text': text.strip(), 'id': m.get('id', '')})
    out.sort(key=lambda m: m['ts'])
    return out


def embed_corpus(texts: list, n_dim: int = 128):
    """TF-IDF -> TruncatedSVD (LSA). Normalized unit vectors, cosine-similar."""
    vec = TfidfVectorizer(
        lowercase=True,
        max_features=20000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.5,
        strip_accents='unicode',
        sublinear_tf=True,
    )
    X = vec.fit_transform(texts)
    svd = TruncatedSVD(n_components=min(n_dim, X.shape[1] - 1), random_state=515)
    E = svd.fit_transform(X)
    E = normalize(E)  # unit-length semantic vectors
    return E, vec, svd


def main():
    print('Extracting user messages ...')
    msgs = extract_user_messages('/Users/space/Downloads/fabric-of.json')
    print(f'  {len(msgs)} user messages, '
          f'{sum(len(m["text"]) for m in msgs):,} chars total')
    print(f'  date range: {msgs[0]["ts_str"]}  ->  {msgs[-1]["ts_str"]}')
    print()

    print('Embedding (TF-IDF + TruncatedSVD, 128 dims) ...')
    texts = [m['text'] for m in msgs]
    E, vec, svd = embed_corpus(texts, n_dim=128)
    print(f'  embedding shape {E.shape}, explained variance {svd.explained_variance_ratio_.sum():.3f}')
    print()

    # 2D projection for viewing (first two SVD dims are a reasonable proxy)
    print('2D projection ...')
    E2 = E[:, :2]
    E2 = (E2 - E2.mean(0)) / (E2.std(0) + 1e-9)

    # 1D projection: first principal direction of the TRAJECTORY of successive
    # differences (so the lenses measure "how the thought moves", not just
    # which topic each message is on).
    delta = np.diff(E, axis=0)
    # project each delta onto its length (total drift between consecutive messages)
    speed = np.linalg.norm(delta, axis=1)
    # 1D semantic signal: first principal direction of the raw embeddings
    svd1 = TruncatedSVD(n_components=1, random_state=515)
    sig_1d = svd1.fit_transform(E).ravel()

    # Classify by keyword. Replace or extend these sets to match your own corpus.
    # The lenses themselves do not depend on classification; the labels are only
    # for coloring the 2D trajectory and summarizing the mix.
    personal_keys = set(os.environ.get('LENS_PERSONAL_KEYS',
        'wife,husband,partner,spouse,family,home,love,marriage,parents,kids,'
        'friend,together,miss,hurt,hope'
    ).lower().split(','))
    work_keys = set(os.environ.get('LENS_WORK_KEYS',
        'code,script,docker,python,repo,github,bug,hash,chain,merkle,kubernetes,'
        'lean,proof,algorithm,api,test,commit,deploy,function'
    ).lower().split(','))
    def label(text):
        low = text.lower()
        p = sum(1 for k in personal_keys if k in low)
        w = sum(1 for k in work_keys if k in low)
        if p > w and p > 0: return 'personal'
        if w > p and w > 0: return 'work'
        if p == 0 and w == 0: return 'other'
        return 'mixed'
    labels = [label(m['text']) for m in msgs]
    from collections import Counter
    print(f'  labels: {dict(Counter(labels))}')
    print()

    # ----- WRITE OUTPUTS -----
    # CSV with previews
    print('Writing CSV preview ...')
    with open(OUT / 'words_of_space.csv', 'w') as f:
        f.write('ts_str,label,char_count,oio_sha256_12,text_preview\n')
        for m, lab in zip(msgs, labels):
            oio_full = oio(m['text'])
            oio_sha = hashlib.sha256(oio_full.encode()).hexdigest()[:12]
            preview = m['text'].replace('\n', ' ').replace(',', ' ')[:140]
            f.write(f'{m["ts_str"]},{lab},{len(m["text"])},{oio_sha},{preview}\n')

    # Full JSON with embeddings and OIO
    print('Writing full JSON (embedding + OIO per message) ...')
    full = []
    for m, lab, e in zip(msgs, labels, E):
        full.append({
            'ts': m['ts'], 'ts_str': m['ts_str'], 'id': m['id'],
            'label': lab, 'chars': len(m['text']),
            'text': m['text'],
            'oio': oio(m['text']),
            'embedding': [float(v) for v in e],
        })
    with open(OUT / 'words_of_space.json', 'w') as f:
        json.dump(full, f, indent=1)

    # 2D trajectory
    with open(OUT / 'trajectory_2d.csv', 'w') as f:
        f.write('ts,label,x,y\n')
        for m, lab, p in zip(msgs, labels, E2):
            f.write(f'{m["ts"]},{lab},{p[0]:.6f},{p[1]:.6f}\n')

    # ----- 5 LENSES on the 1D semantic trajectory -----
    from lenses import LENSES, p_against_shuffles
    print()
    print('Five lenses on the 1D semantic trajectory of your words:')
    print(f'{"lens":<22}{"value":>10}{"p vs 19 shuffles":>22}')
    print('-' * 56)
    results = []
    for name in LENSES:
        v, p = p_against_shuffles(sig_1d, name)
        tag = '*' if (not np.isnan(p) and p <= 0.05) else ' '
        print(f'{name:<22}{v:>10.4f}{p:>21.3f}  {tag}')
        results.append((name, v, p))

    with open(OUT / 'lens_signature.txt', 'w') as f:
        f.write('Five lenses on the 1D semantic trajectory of Space words, fabric-of.json\n')
        f.write('=' * 70 + '\n')
        f.write(f'n messages: {len(msgs)}, embedding dim: {E.shape[1]}\n')
        for n, v, p in results:
            f.write(f'  {n:<22} value={v:+.4f}  p={p:.3f}\n')
    print()
    print('Outputs written to:')
    for f in sorted(OUT.iterdir()):
        print(f'  {f}  ({f.stat().st_size:,} bytes)')


if __name__ == '__main__':
    main()
