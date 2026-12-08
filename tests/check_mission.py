"""Build check: make a small island and write its server mission, the way a real build does.
Run from the repository folder:  python tests/check_mission.py <output folder>"""
import os
import struct
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from atlas import pipeline, mission, meshes   # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else "ci_out"
spec = pipeline.clean_spec(dict(name="CI Test", wild=True, relief=2, locations=[], seed=3))
spec["_preview"] = True
h, locs, rds = pipeline.make_world(spec, print)
lots = spec["_wild"]["sites"]
d = mission.write_server_mission(out, "citest", "CI Test", pipeline.VERSION, h, spec["size_m"], lots, locs, spec["_wild"]["roads"],
                                 [], {}, os.path.join(out, "cache"), print)
for root, _, files in os.walk(d):
    for f in files:
        if f.endswith(".xml"):
            ET.parse(os.path.join(root, f))
with open(os.path.join(d, "areaflags.map"), "rb") as f:
    head = struct.unpack("<6I", f.read(24))
assert head[:2] == (4096, 4096) and head[2] == spec["size_m"], head
assert os.path.getsize(os.path.join(d, "areaflags.map")) == 24 + 4096 * 4096 * 5
for need in ("init.c", "db/types.xml", "cfgplayerspawnpoints.xml", "cfgeventspawns.xml", "env/zombie_territories.xml", "mapgrouppos.xml", "README.txt"):
    assert os.path.isfile(os.path.join(d, *need.split("/"))), need
assert open(os.path.join(d, "cfgplayerspawnpoints.xml")).read().count("<pos ") >= 20
assert meshes.mesh_bytes([out], "nothing\\here.p3d") is None
print("Server mission check passed:", d)
