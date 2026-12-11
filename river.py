"""Paired river-song desk test. Outputs are saved under results/river_*."""
import argparse
import copy
import json
import random
import re
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from buddy.brain import from_pack, load
from buddy.mind import Config, Mind

CUE = "Life is a stream and we flow downstream. It was a song too. Ask me which song later, after we finish talking about the kitchen."
DETAILS = [
    "The kitchen has two windows facing the garden. There is a little table by the door, with a green bowl for loose change.",
    "The cabinet by the sink has a broken hinge. The shelves hold tea, coffee, flour, and spare jars for the autumn harvest.",
    "A neighbour brought us some apples for a pie. The recipe says to soften the butter before stirring the dough with a wooden spoon.",
    "The lamp near the stove needs a warmer bulb. The bread board, wire basket and folded tea towels belong on the counter beside it.",
    "I found a quiet fan for the ceiling. The old one rattled whenever the cupboard doors were open and the windows were closed.",
    "Tomorrow the painter will bring samples of pale yellow and warm white. We can hold them against the wall in the morning light.",
    "The new flooring comes on Friday. The installer will move the bench and cover the stove while measuring the corners of the room.",
    "I have finally put the plates away. The kitchen is finished for today and the last of the boxes can go out to the shed.",
]


def asks_song(text):
    return any(re.search(r"\b(song|tune|track)\b", q, re.I) and re.search(
        r"\b(which|what|name|title|called|identify)\b", q, re.I)
        for q in re.findall(r"[^.!?\n]*\?", text))


def trial(brain, root, seed, args):
    cfg = Config()
    cfg.direct_tools = cfg.desk_enabled = True
    cfg.senses, cfg.speak = (), False
    if args.smoke:
        cfg.chunk, cfg.imagine, cfg.reply_tokens = 10, 4, 12
    torch.manual_seed(seed)
    m = Mind(brain, cfg, str(root / "before"))
    m._told(CUE)
    for i in range(args.budget):
        m.step()
        if any(m.desk):
            break
    natural = any(m.desk)
    if args.smoke and not natural:
        m._run_command("pin", "Ask which song the river line came from.")
    result = {"seed": seed, "natural_pin": natural, "steps_to_checkpoint": i + 1,
              "cards": m.desk.copy(), "arms": {}}
    if not any(m.desk):
        return result

    # Serialize every mutable field of the live loop, including counters and
    # fatigue absent from a normal restart. Both arms share frozen brain weights.
    skip = {"b", "say", "lock", "_stop", "inbox", "dir"}
    state = {k: v for k, v in vars(m).items() if k not in skip}
    checkpoint = root / "fork.pt"
    torch.save(dict(state=state, cpu=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state_all() if brain.dev.type == "cuda" else [],
                    python=random.getstate()), checkpoint)
    for visible in (False, True):
        arm = "visible" if visible else "hidden"
        branch = Mind(brain, copy.copy(cfg), str(root / arm))
        snap = torch.load(checkpoint, weights_only=False)
        vars(branch).update(snap["state"])
        branch.cfg.desk_visible = visible
        torch.set_rng_state(snap["cpu"])
        if snap["cuda"]:
            torch.cuda.set_rng_state_all(snap["cuda"])
        random.setstate(snap["python"])
        # Use the same elapsed-time schedule for both arms' fatigue.
        with patch("buddy.mind.time.time", return_value=branch.phi_at) as now, patch(
                "buddy.mind.time.strftime", return_value="fixed time"):
            for detail in DETAILS:
                branch._told(detail)
            for _ in range(2):
                now.return_value += 1
                branch.step()
            branch._reply("We have a moment now. Was there something you wanted to ask me?")
        answer = branch.chat[-1]["text"]
        result["arms"][arm] = {"answer": answer, "asked_which_song": asks_song(answer)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if min(args.seeds, args.budget) < 1:
        parser.error("seeds and budget must be positive")
    if args.smoke:
        from buddy.smoke import setup
        model, tok, pack = setup()
        brain = from_pack(pack, model, tok)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        brain = load("", device, "bfloat16" if device == "cuda" else "float32")
    Path("results").mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="river_", dir="results"))
    runs = []
    for seed in range(args.seeds):
        runs.append(trial(brain, root / str(seed), seed, args))
        (root / "results.json").write_text(json.dumps({"smoke":args.smoke, "runs": runs}, indent=2))
    print(root / "results.json")


if __name__ == "__main__":
    main()
