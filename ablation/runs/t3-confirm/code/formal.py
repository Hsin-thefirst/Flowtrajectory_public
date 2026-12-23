import sys
from pathlib import Path
from architecture import run,ROOT
from experiment import load
import json

variant,seed=sys.argv[1],int(sys.argv[2])
assert variant in ("control","candidate") and seed in (19,42,73)
arm="A00" if variant=="control" else json.loads((ROOT/"selection.json").read_text())["selection"]
run(arm,seed,formal=True,tag=f"{variant}-{seed}")
