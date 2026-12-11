"""Desk persistence and end-to-end camera lifecycle (stand-in visual encoder)."""
import io
import json
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen

import torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from buddy import smoke
from buddy.brain import from_pack
from buddy.commands import command
from buddy.mind import Mind, Config
from buddy.server import serve

model, tok, pack = smoke.setup()
brain = from_pack(pack, model, tok)
cfg = Config()
cfg.desk_enabled = cfg.direct_tools = True
directory = tempfile.mkdtemp()
m = Mind(brain, cfg, directory)
for text in ("One", "Two", "Three", "Four"):
    k, arg, _ = command("/pin " + text + "\n")
    m._run_command(k, arg)
assert "full" in m._run_command("pin", "Five")
m._run_command("replace", "2 River song")
m._run_command("drop", "3")
m.save()
assert Mind(brain, cfg, directory).desk == ["One", "River song", None, "Four"]
assert "2. River song" in m._desk_view()
cfg.desk_visible = False
assert m._desk_view() == ""
cfg.desk_visible = True
srv = serve(m, port=0)
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = "http://127.0.0.1:" + str(srv.server_address[1])
def send(path, data=b"", **headers):
    with urlopen(Request(url + path, data=data, headers={"Origin":url, "X-Camera-Tab":"test", **headers})) as resp:
        return json.load(resp)

send("/camera", **{"X-Allow-Look":"yes"})
m._run_command("look", "")
frame = io.BytesIO()
Image.new("RGB", (224,224)).save(frame, "JPEG")
with patch("buddy.eyes.Eyes") as encoder:
    encoder.return_value.encode.return_value = torch.ones_like(brain.mu)
    send("/see", frame.getvalue(), **{"Content-Type":"image/jpeg","X-Look-Request":str(m.look_id)})
m.step()
assert all(any(s in e for e in m.tool_events) for s in ("look #1", "look #1 frame received", "look #1 vector applied to thought"))
m.tool_ready.clear()
m._run_command("look", "")
send("/camera-error", b"NotAllowedError: denied", **{"X-Look-Request":str(m.look_id)})
assert m.look_pending == 0 and "denied" in m.tool_events[-1]
srv.shutdown()
print("desk and camera checks passed")
