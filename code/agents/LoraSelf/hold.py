"""Run an existing agent script unchanged on the holdout views: patch every loaded module's HUB to the views root.
usage: hold.py SCRIPT_DIR SCRIPT.py ARGS..."""
import importlib, os, sys
VIEWS = "/home/team06/wg/hf/views"
d, script = sys.argv[1], sys.argv[2]
sys.argv = [os.path.join(d, script)] + sys.argv[3:]
sys.path.insert(0, d)
os.chdir(d)
mod = importlib.import_module(script[:-3])
for m in list(sys.modules.values()):
    if getattr(m, "HUB", None) == "/var/cache/genealogy-hackathon/hub":
        m.HUB = VIEWS
mod.main()
