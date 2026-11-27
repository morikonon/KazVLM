"""Caption metrics that work on Kazakh Cyrillic text, with per-image values for the bootstrap.

BLEU, ROUGE-L and CIDEr-D follow the coco-caption definitions but tokenize with a Unicode
word regex (the PTB/rouge_score tokenizers drop Cyrillic). chrF++, METEOR and BERTScore use
their reference libraries.
"""
import math
import re
from collections import Counter

import numpy as np

KAZAKH_LETTERS = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
DIALOGUE = re.compile(r"\?|\bӘрине\b|\bҚалайсыз\b|\bжауап\s*:|\bСәлем\b|\bСуретте не\b", re.IGNORECASE)
WORD = re.compile(r"\w+")

try:
    from sacrebleu.tokenizers.tokenizer_13a import Tokenizer13a

    _tok13a = Tokenizer13a()
except ImportError:
    _tok13a = None


def words(text):
    return WORD.findall(text.lower())


def bleu_tokens(text):
    return words(text) if _tok13a is None else _tok13a(text.lower()).split()


def _ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


# ---------- BLEU-4: corpus score from per-image sufficient statistics ----------

def bleu_stats(hyp, refs):
    """[match_1..4, total_1..4, hyp_len, closest_ref_len]."""
    h = bleu_tokens(hyp)
    rs = [bleu_tokens(r) for r in refs]
    matches = []
    for n in range(1, 5):
        max_ref = Counter()
        for r in rs:
            max_ref |= _ngrams(r, n)
        matches.append(sum((_ngrams(h, n) & max_ref).values()))
    totals = [max(len(h) - n + 1, 0) for n in range(1, 5)]
    closest = min((abs(len(r) - len(h)), len(r)) for r in rs)[1]
    return matches + totals + [len(h), closest]


def bleu_from_totals(t):
    matches, totals, hyp_len, ref_len = t[:4], t[4:8], t[8], t[9]
    if min(matches) == 0:
        return 0.0
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
    return float(bp * math.exp(np.mean(np.log(np.asarray(matches) / np.asarray(totals)))))


def bleu_from_stats(stats):
    return bleu_from_totals(np.asarray(stats, dtype=float).sum(axis=0))


# ---------- ROUGE-L (coco-caption: best precision and best recall over references, beta = 1.2) ----------

def _lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(hyp, refs, beta=1.2):
    h = words(hyp)
    if not h:
        return 0.0
    pairs = [(_lcs(h, t), len(t)) for t in map(words, refs)]
    p = max(lcs / len(h) for lcs, _ in pairs)
    r = max(lcs / max(n, 1) for lcs, n in pairs)
    return 0.0 if p == 0 or r == 0 else (1 + beta ** 2) * p * r / (r + beta ** 2 * p)


# ---------- CIDEr-D (coco-caption: document frequencies over the evaluated references) ----------

def cider_d(hyps, refs_list, sigma=6.0):
    def counts(text):
        tokens = words(text)
        return [_ngrams(tokens, n) for n in range(1, 5)]

    ref_counts = [[counts(r) for r in refs] for refs in refs_list]
    df = Counter(g for refs in ref_counts for g in {g for rc in refs for c in rc for g in c})
    log_n = math.log(len(refs_list))

    def vec(c):
        v = [{g: tf * (log_n - math.log(max(1.0, df[g]))) for g, tf in cn.items()} for cn in c]
        return v, [math.sqrt(sum(x * x for x in vn.values())) for vn in v], sum(c[1].values())

    scores = np.zeros(len(hyps))
    for k, (hyp, refs) in enumerate(zip(hyps, ref_counts)):
        vh, nh, lh = vec(counts(hyp))
        total = 0.0
        for vr, nr, lr in map(vec, refs):
            penalty = math.exp(-((lh - lr) ** 2) / (2 * sigma ** 2))
            for n in range(4):
                val = sum(min(x, vr[n].get(g, 0.0)) * vr[n].get(g, 0.0) for g, x in vh[n].items())
                if nh[n] and nr[n]:
                    val /= nh[n] * nr[n]
                total += val * penalty
        scores[k] = total / 4 / len(refs) * 10.0
    return scores


# ---------- library metrics ----------

def chrf_pp(hyps, refs_list):
    """Sentence-level chrF++ (best reference), averaged over images."""
    from sacrebleu.metrics import CHRF

    chrf = CHRF(word_order=2)
    return np.array([chrf.sentence_score(h, r).score / 100 for h, r in zip(hyps, refs_list)])


def meteor(hyps, refs_list):
    """NLTK METEOR; its stemmer and WordNet synonyms are English-only, so for Kazakh it is close to exact matching."""
    import nltk
    from nltk.translate.meteor_score import meteor_score

    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet", quiet=True)
    return np.array([meteor_score([words(r) for r in refs], words(h)) for h, refs in zip(hyps, refs_list)])


def bertscore_f1(hyps, refs_list, model_type, batch_size=64):
    from bert_score import score

    return score(hyps, refs_list, model_type=model_type, batch_size=batch_size, verbose=False)[2].numpy()


# ---------- diagnostics ----------

def has_repetition(text):
    w = words(text)
    trigrams = list(zip(w, w[1:], w[2:]))
    return any(a == b for a, b in zip(w, w[1:])) or len(trigrams) != len(set(trigrams))


def kazakh_letter_share(texts):
    letters = [ch for t in texts for ch in t if ch.isalpha()]
    return sum(ch in KAZAKH_LETTERS for ch in letters) / max(len(letters), 1)


def diagnostics(hyps, refs_list):
    return {
        "mean_words": float(np.mean([len(words(h)) for h in hyps])),
        "repetition_pct": 100 * float(np.mean([has_repetition(h) for h in hyps])),
        "dialogue_style_pct": 100 * float(np.mean([bool(DIALOGUE.search(h)) for h in hyps])),
        "kazakh_letter_ratio": kazakh_letter_share(hyps) / max(kazakh_letter_share([r for refs in refs_list for r in refs]), 1e-9),
        "empty_pct": 100 * float(np.mean([not h.strip() for h in hyps])),
    }


# ---------- bootstrap ----------

def bootstrap_weights(n, resamples, seed=0):
    """Row r counts how often each image is drawn in resample r, so weights @ per_image gives resampled sums."""
    idx = np.random.default_rng(seed).integers(0, n, size=(resamples, n))
    flat = (np.arange(resamples)[:, None] * n + idx).ravel()
    return np.bincount(flat, minlength=resamples * n).reshape(resamples, n).astype(float)


def ci(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def mean_ci(values, resamples=1000, seed=0):
    values = np.asarray(values, dtype=float)
    return ci(bootstrap_weights(len(values), resamples, seed) @ values / len(values))


def paired_p_value(diffs):
    """Two-sided paired-bootstrap p-value for H0: no difference."""
    diffs = np.asarray(diffs)
    return float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))


# ---------- inter-annotator agreement ----------

def krippendorff_alpha(units, level="interval"):
    """units: per-item rating lists (None = missing); level: 'interval' or 'nominal'."""
    units = [u for u in ([v for v in u if v is not None] for u in units) if len(u) >= 2]
    if not units:
        return float("nan")

    def dist(a, b):
        return (a - b) ** 2 if level == "interval" else float(a != b)

    n = sum(map(len, units))
    observed = sum(sum(dist(a, b) for a in u for b in u) / (len(u) - 1) for u in units) / n
    counts = Counter(v for u in units for v in u)
    expected = sum(ca * cb * dist(a, b) for a, ca in counts.items() for b, cb in counts.items()) / (n * (n - 1))
    return float("nan") if expected == 0 else 1 - observed / expected  # undefined without variation
