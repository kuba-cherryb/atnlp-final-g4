# Annotation guidelines (LLM-judge validation)

Each row shows a question, the gold answer followed by its accepted aliases
(`gold_aliases`, separated by ` | `; the aliases are normalised: lowercase, no
articles or punctuation), and a system answer. Label the answer 1 (correct) or
0 (incorrect) in `human_label`, and write your name in `annotator`.

Judge against the gold answer and aliases only, not your own knowledge: never
look anything up. EM and judge verdicts are hidden on purpose; don't look them
up before you finish.

| Case | Label |
|---|---|
| Matches the gold answer or an alias | 1 |
| Paraphrase or other name for the same thing, missing from the alias list ("JFK" for "John F. Kennedy") | 1 |
| Right answer plus extra words ("Paris, the capital of France") | 1 |
| Spelling variant or small typo of the right answer ("Tchaikovski") | 1 |
| Same value in another format ("1066" vs "the year 1066", "5" vs "five") | 1 |
| Too vague or only partly right ("Kennedy" when the gold is "Robert Kennedy") | 0 |
| Extra words that change the answer ("Paris, Texas" when the gold is the French capital) | 0 |
| Several answers hedged together ("either X or Y") | 0 |
| Refusal or no answer ("I don't know", "not mentioned in the text") | 0 |
| Wrong | 0 |
| Sole name instead of name + surname | 0 |
| More formal name | 1 | 

Add a row the first time you meet a new kind of case, so later rows are
labelled the same way.