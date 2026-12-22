"""Run from a checkout of origin/scaling-experiment-setup-7824869271247364182, after ScalingExperiment/run_experiment.py has trained its models."""
import sys, torch; sys.path.insert(0, ".")
from Models.VariantB import bind_object_to_action as b
for d in (64, 128, 256): print(d, "target in object_index:", "file:docs/target.txt" in torch.load(f"models_d{d}.pt")["object_index"])
print("forced correct pick binds to", b("MOVE", ("file", "docs/target.txt"), None, None, {"maint": 1., "archive": 1.}))
