"""Four stable, numbered text slots, serialized with the rest of mind.json."""
def edit(slots, action, argument, tokenizer):
    if action == "pin":
        if None not in slots:
            return "Desk full (1–4). Use /replace N text or /drop N."
        index, text = slots.index(None), argument
    else:
        bits = argument.split(maxsplit=1)
        if not bits or bits[0] not in ("1", "2", "3", "4"):
            return "Use a slot number from 1 to 4."
        index = int(bits[0]) - 1
        if action == "drop":
            if len(bits) != 1:
                return "Use /drop N."
            slots[index] = None
            return f"Cleared slot {index + 1}."
        text = bits[1] if len(bits) == 2 else ""
    text = " ".join(text.replace("⟦", "(").replace("⟧", ")").split())
    if not text:
        return "Supply a short note."
    ids = tokenizer.encode(text, add_special_tokens=False)
    slots[index] = tokenizer.decode(ids[:32]).strip()
    return f"Saved slot {index + 1}."
