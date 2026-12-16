# Capstone — controlled-quality listing copy (Khmer + English)

Created at sheet 26. Nothing here until then; the four checkpoints come first.

Planned layout:

```
capstone/
  data/        listings.csv (provenance per row), splits.json
  prompts/     baseline.txt, degraded.txt  (the two quality levels)
  scorer/      embed.py, rubric.py         (rho >= 0.7 vs human ratings)
  app/         streamlit app: attributes -> 3 variants x 2 levels
  panel/       blind_pairs.csv, analysis.py  (>= 70% agreement)
```

Pass condition: `python ../run_all.py 26` stays green while you build it.
