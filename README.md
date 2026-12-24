# Semantic Field Matching Benchmark

Two technical descriptions often name the same property differently, for example "maximum spindle
speed" and "n_max". How many are matched correctly by the name alone, by embedding similarity, and by
embedding similarity after a rule-based filter? All data is synthetic. No GPU is used.

## Results
F1 on 200 test pairs, with 95 percent intervals. The run took 50 seconds on an Intel Core i5-11600K.

| Method | Synonym | Abbreviation | German term | Other unit | All |
|---|---|---|---|---|---|
| Name only | 0.19 [0.05, 0.33] | 0.01 [0.00, 0.03] | 0.27 [0.16, 0.40] | 1.00 [1.00, 1.00] | 0.32 [0.26, 0.37] |
| Embedding | 0.77 [0.67, 0.87] | 0.52 [0.39, 0.64] | 0.19 [0.08, 0.30] | 0.99 [0.97, 1.00] | 0.55 [0.49, 0.61] |
| Filter and embedding | 0.94 [0.89, 0.97] | 0.85 [0.77, 0.92] | 0.69 [0.58, 0.80] | 0.99 [0.97, 1.00] | 0.81 [0.75, 0.86] |

![F1 by method and kind of renaming](results/f1_by_renaming.png)

- The filter with embedding is best overall: F1 is 0.81, against 0.55 without the filter and 0.32 by name.
- The embedding helps with synonyms and abbreviations, but not with German terms: 0.19 against 0.27 by
  name, with overlapping intervals. The filter raises German terms to 0.69, still the weakest group.
- "Other unit" is easy for every method because the name stays the same; it says little about them.
- "No match" remains difficult: even the best method gives a wrong answer for 39 percent of the
  dropped properties. Its overall precision (0.76) is therefore lower than its recall (0.85).

## Method
1. **Data.** A hand-written catalogue holds 60 properties of six components. In each seeded pair, the second
   model keeps 6 of 8 properties, each with a synonym, abbreviation, German term or other unit. The description is always paraphrased, or
   translated for German terms.
2. **Matching.** *Name only* compares normalised strings. *Embedding* compares name, description and unit
   as one text. *Filter and embedding* first removes other data types and physical dimensions.
3. **Threshold.** Below it, a method answers "no match". It is selected by F1 on 100 development pairs,
   whose components never occur in the test pairs. Selected values: 0.375 for names, 0.423 for the
   embedding and -0.018 for filter and embedding. The last one rejects almost nothing, so its "no match"
   answers come from the filter.
4. **Metrics.** Intervals resample whole properties, with the threshold held fixed. "All" also counts answers for dropped properties.

## Reproduce
Only the installation and the download need a network. The tests do not need the model.
```
python3.12 -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
hf download sentence-transformers/all-MiniLM-L6-v2 --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
  --local-dir assets/sentence-transformers--all-MiniLM-L6-v2
pytest && python run.py
```

## Limits
- The test pairs reuse 40 properties written by one author; they do not replace industrial data.
- Data types and units are always correct here, so the filter never removes a right match.
- The name method sees no description, and no filter-only method shows what the embedding adds to it.
- Each source property is matched on its own; two of them may choose the same target.
- One embedding model is tested, and it was trained mainly on English text.
