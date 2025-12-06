def pick_device(pref: str = "auto"):
    if pref!="auto": return pref
    try:
        import torch
        if torch.cuda.is_available(): return "cuda"
    except Exception:
        pass
    return "cpu"
