"""Check GPU, packages and model access on the run server (no data needed)."""
from _common import parser, setup

a, cfg = setup(parser(__doc__))
ok = True


def check(name, fn):
    global ok
    try:
        msg = fn()
        print(f"[ok]   {name}: {msg}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")


def torch_info():
    import torch
    assert torch.cuda.is_available(), "CUDA not available"
    gpus = [f"{torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory / 2**30:.0f} GB)"
            for i in range(torch.cuda.device_count())]
    return f"torch {torch.__version__}, CUDA {torch.version.cuda}, GPUs: {gpus}"


check("torch / CUDA", torch_info)
check("sam3", lambda: __import__("sam3").__file__)
check("moge", lambda: __import__("moge").__file__)
check("transformers", lambda: __import__("transformers").__version__)
check("torchvision RAFT", lambda: __import__("torchvision.models.optical_flow", fromlist=["raft_large"]).raft_large.__name__)
check("triton (MoGe-3 FlexGEMM path)", lambda: __import__("triton").__version__)
check("opencv", lambda: __import__("cv2").__version__)
check("spaCy en_core_web_sm (optional)", lambda: __import__("spacy").load("en_core_web_sm").meta["version"])


def hf_access(repo):
    def f():
        from huggingface_hub import model_info
        return f"{model_info(repo).id} accessible"
    return f


for repo in ("facebook/sam3.1", cfg["perception"]["moge"]["repo"], cfg["perception"]["dinov2"],
             cfg["perception"]["clip"], cfg["videomae"]["repo"], "Qwen/Qwen3-8B"):
    check(f"HF {repo}", hf_access(repo))
print("use_fa3 =", cfg["perception"]["sam3"]["use_fa3"], "(keep false on RTX 3090 / Ampere)")
print("ALL OK" if ok else "Some checks failed (see above)")
