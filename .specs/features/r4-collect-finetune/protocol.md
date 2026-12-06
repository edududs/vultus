# R4 — Recording protocol (for the owner)

One `vlts collect` run = one **take** ≈ 1.5 min: 5 s to get ready, then for each of the 7 expressions
(angry, disgust, fear, happy, sad, surprise, neutral) a 3 s cue and 10 s of capture. During the 10 s of the
six expressions: **start subtle and end strong**; for **neutral: a relaxed face**, no expression held. Always
move the head a little (turn/tilt ~15°) and keep looking roughly at the screen.
`q`/Esc aborts and discards the take; nothing half-written is kept.

## Conditions (tag both sides, every take)

| Axis | Tags | Meaning |
| ---- | ---- | ------- |
| glasses | `glasses` / `no-glasses` | wearing them or not |
| distance | `near` / `far` | ~60 cm at the laptop / ~1.5–2 m away |
| light | `day` / `lamp` | daylight / evening room lamp |

Optional extra tags (free): `side-light`, `backlight`, `hat`, `tired`… — use them consistently.

## Plan: 16 takes ≈ 25 min of recording, over ≥ 2 sessions

| Session | Light | Takes (2 of each) | Time |
| ------- | ----- | ----------------- | ---- |
| A (daytime) | `day` | glasses+near, glasses+far, no-glasses+near, no-glasses+far | 8 takes ≈ 12 min |
| B (evening, another day if possible) | `lamp` | same four combinations | 8 takes ≈ 12 min |

Command (one take; change the tags each time):

```
uv run vlts collect --root D:\Projects\visao-computacional\vultus\data\collect --models-dir D:\Projects\visao-computacional\vultus\models --tag no-glasses --tag near --tag day
```

After each session: `uv run vlts collect list --root D:\Projects\visao-computacional\vultus\data\collect`
shows takes × tags × faces per expression, the split, and what is still missing.

## Minimum to start

- **8 takes** (session A alone): every tag value in 4 takes → 1–2 test, 1–2 validation, ≥ 4 train. Enough for
  the crop study and calibration; the fine-tune is better after session B.
- Each expression ≥ 20 faces in every take (`list` flags short ones — redo that take).

## Tips

- "Far": stand or sit back until your face is about a quarter of the frame height.
- "sad" is hard: lower the lip corners, raise the inner brows, look down slightly. "fear": eyes wide, brows up
  and together, lips stretched. "disgust": nose wrinkled, upper lip raised.
- If you laugh or break the expression, press `q` and redo the take — it costs 1.5 min.
