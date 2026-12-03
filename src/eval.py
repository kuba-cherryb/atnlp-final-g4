import re
import string
from collections import Counter

# --- Copied verbatim from evaluation/triviaqa_evaluation.py,
# --- github.com/mandarjoshi90/triviaqa (Apache-2.0). Do not edit.

def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def handle_punc(text):
        exclude = set(string.punctuation + "".join([u"‘", u"’", u"´", u"`"]))
        return ''.join(ch if ch not in exclude else ' ' for ch in text)

    def lower(text):
        return text.lower()

    def replace_underscore(text):
        return text.replace('_', ' ')

    return white_space_fix(remove_articles(handle_punc(lower(replace_underscore(s))))).strip()


def f1_score(prediction, ground_truth):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def exact_match_score(prediction, ground_truth):
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def metric_max_over_ground_truths(metric_fn, prediction, ground_truths):
    scores_for_ground_truths = []
    for ground_truth in ground_truths:
        score = metric_fn(prediction, ground_truth)
        scores_for_ground_truths.append(score)
    return max(scores_for_ground_truths)


def get_ground_truths(answer):
    return answer['NormalizedAliases'] + [normalize_answer(ans) for ans in answer.get('HumanAnswers', [])]


# --- end of official code

### Answer matching

def clean_aliases(aliases):
    """Normalise, drop empty strings, remove duplicates (keeps order)."""
    seen, out = set(), []
    for a in aliases:
        n = normalize_answer(a)
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    return out


def contains_answer(text, aliases):
    """True if any alias appears in `text` as whole words, after normalisation.
    `aliases` must come from clean_aliases()."""
    padded = f" {normalize_answer(text)} "
    return any(f" {a} " in padded for a in aliases)


