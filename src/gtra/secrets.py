"""
Read API keys from Colab secrets (or environment variables) under any of their usual names.

    from gtra.secrets import load_keys
    KEYS = load_keys()          # KEYS["NCBI_API_KEY"] is filled from NCBI_KEY, NCBI_API_KEY, ...

Every key found is also exported under its canonical name in os.environ, so the rest of the
code only ever uses the canonical names. Values are never printed.
"""
from __future__ import annotations

import os

ALIASES = {
    "OPENAI_API_KEY": ["OPENAI_API_KEY", "OPENAI_KEY", "OPENAI"],
    "DEEPSEEK_API_KEY": ["DEEPSEEK_API_KEY", "DEEPSEEK_KEY", "DEEPSEEK"],
    "OPENALEX_API_KEY": ["OPENALEX_API_KEY", "OPENALEX_KEY", "OPENALEX"],
    "NCBI_API_KEY": ["NCBI_API_KEY", "NCBI_KEY", "ENTREZ_API_KEY", "PUBMED_API_KEY"],
    "S2_API_KEY": ["S2_API_KEY", "SEMANTIC_SCHOLAR_API_KEY", "S2_KEY", "SEMANTIC_SCHOLAR_KEY"],
    "LENS_TOKEN": ["LENS_TOKEN", "LENS_API_KEY", "LENS_KEY"],
    "CORE_API_KEY": ["CORE_API_KEY", "CORE_KEY"],
    "CINII_APPID": ["CINII_APPID", "CINII_APP_ID", "CINII_KEY"],
    "GROBID_URL": ["GROBID_URL", "GROBID_SERVER", "GROBID_SERVER_URL", "GROBID_API", "GROBID_HOST",
                   "GROBID_ADDRESS", "GROBID_ENDPOINT", "GROBID_ADRESS", "GROBID"],
    "HF_TOKEN": ["HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN"],
    "AWS_ACCESS_KEY_ID": ["AWS_ACCESS_KEY_ID", "AWS_KEY_ID", "AWS_ACCESS_KEY"],
    "AWS_SECRET_ACCESS_KEY": ["AWS_SECRET_ACCESS_KEY", "AWS_SECRET_KEY", "AWS_SECRET"],
    "OVERTON_API_KEY": ["OVERTON_API_KEY", "OVERTON_KEY", "OVERTON"],
    "GCP_PROJECT": ["GCP_PROJECT", "GCP_PROJECT_ID", "GOOGLE_CLOUD_PROJECT", "BIGQUERY_PROJECT", "BQ_PROJECT"],
}


def _colab_get(name: str):
    try:
        from google.colab import userdata
        return userdata.get(name)
    except Exception:
        return None


def load_keys(wanted=None, verbose: bool = True) -> dict[str, str | None]:
    keys = {}
    for canon in wanted or ALIASES:
        val, src = None, None
        for name in ALIASES.get(canon, [canon]):
            val = os.environ.get(name) or _colab_get(name)
            if val:
                src = name
                break
        keys[canon] = val or None
        if val:
            os.environ[canon] = val
        if verbose:
            print(f"{canon:17s} " + (f"set (from {src})" if val else "-"))
    return keys
