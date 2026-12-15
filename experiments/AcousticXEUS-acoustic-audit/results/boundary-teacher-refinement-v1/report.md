# Boundary teacher refinement

Training grid: 48 configurations. Development evaluated only baseline and two training-selected arms.

## Development at 20 ms
- baseline: F1=0.5135284373274434, short recall=0.05533596837944664, precision=0.6007751937984496, recall=0.4484088717454195
- best_f1: F1=0.5617116397892384, short recall=0.14624505928853754, precision=0.5580583756345178, recall=0.565413050466088
- best_short: F1=0.5612164916131055, short recall=0.14888010540184454, precision=0.5477356181150551, recall=0.5753776920604308

Width selected on training aligned-frame F1 at fixed target threshold 0.5, reference window ±20 ms. Raw peak metrics are independent of width. Paired cluster intervals are nominal, exploratory; development has been examined in earlier audit and is not a fresh test set. No recognition training or protected evaluation.
