# Experiments — why we kept v2

Gate: 100 videos (50 event, 50 no-event), 1 fps, 2-of-3 confirmation,
conf 0.40, imgsz 960.

| Model | Events detected | False alarms | Verdict |
|---|---|---|---|
| v2 (D-Fire + sampled FASDD) | 42/50 | 14/50 | adopted |
| v3 (nearly all FASDD + D-Fire) | 24/50 | 15/50 | rejected |
| v3b (v3 fine-tuned on D-Fire) | 19/50 | 13/50 | rejected |
| v2 steam fine-tune | 23/50 | 11/50 | rejected |

Lesson: more data is not better data. Training away from small, distant
surveillance smoke collapses real detection, even when image metrics
improve. The steam fine-tune fixed distant steam (0/16 false alarms)
but lost almost half the real events, so distant steam is handled in
the Master/context layer instead.
