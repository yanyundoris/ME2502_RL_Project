import inspect
from pathlib import Path
import shutil

from transformers import AutoConfig, AutoModel, AutoTokenizer

from .common import DecisionModel, _no_init_weights


TOKENS = {"cls_token": "<|begin_of_text|>", "sep_token": "<|parallel_sep|>",
          "mask_token": "<|mask|>", "pad_token": "<|end_of_text|>"}
TOKEN_IDS = [128000, 128003, 128002, 128001]


def prepare_tokenizer(path):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    size = len(tok)
    tok.add_special_tokens(TOKENS)
    if len(tok) != size:
        raise ValueError("EuroBERT structural tokens must reuse the existing vocabulary")
    for token, index in zip(TOKENS.values(), TOKEN_IDS):
        if tok.encode(token, add_special_tokens=False) != [index]:
            raise ValueError("Unexpected EuroBERT structural token: " + token)
    return tok


def build_eurobert_model(cfg, encoder_dir=None, pretrained=True):
    import transformers
    if transformers.__version__ != "4.57.6":
        raise RuntimeError("EuroBERT research adapter requires transformers==4.57.6")
    if cfg.get("option_layout", "sequential") != "sequential":
        raise ValueError("EuroBERT supports sequential candidates only")
    source = Path(encoder_dir or cfg["encoder"])
    if not source.is_dir():
        raise ValueError("EuroBERT requires a local encoder directory")
    ecfg = AutoConfig.from_pretrained(source, trust_remote_code=True, local_files_only=True)
    ecfg._attn_implementation = "sdpa"
    loading = not pretrained or encoder_dir is not None
    if loading:
        with _no_init_weights():
            enc = AutoModel.from_config(ecfg, trust_remote_code=True)
    else:
        enc = AutoModel.from_pretrained(source, config=ecfg, trust_remote_code=True,
                                        local_files_only=True)
    # Keep the local model implementation with every saved encoder config.
    enc.config.register_for_auto_class()
    return DecisionModel(enc, cfg.get("head_layers", 2), len(cfg.get("act_costs", {})) + 1,
                         no_init=loading)


def save_encoder(model, directory):
    directory = Path(directory)
    model.encoder.config.save_pretrained(directory)
    source = Path(inspect.getfile(type(model.encoder)))
    shutil.copyfile(source, directory / source.name)
