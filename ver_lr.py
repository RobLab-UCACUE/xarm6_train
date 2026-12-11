import sys, glob, os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
run = os.path.expanduser(sys.argv[1])
ea = EventAccumulator(run, size_guidance={"scalars": 0}); ea.Reload()
tags = ea.Tags()["scalars"]
print("etiquetas Loss/Policy:", [t for t in tags if t.startswith(("Loss", "Policy"))])
for tag in ("Loss/learning_rate", "Loss/surrogate", "Loss/value_function", "Loss/entropy"):
    if tag in tags:
        ev = ea.Scalars(tag)
        print(tag, [(e.step, round(e.value, 6)) for e in ev[::100]] + [(ev[-1].step, round(ev[-1].value, 6))])
