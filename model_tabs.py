# Part of live-weights (5d0d551), cut to what this tool uses. https://github.com/Aero-by-AI/live-weights
import json
import os
import re


# ===== method_tools =====
method_tools_SRV = None


# ===== diff_repair =====
diff_repair_SRV = None


# ===== family_effect =====
FE_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'family_effect')
FE_GUARDA = {}


def _fe_nome(s):
    return re.sub(r'-\d{5}-of-\d{5}|\.gguf$', '', os.path.basename(s.modelo)) if s else ''


def _fe_tabela():
    """{tensor type: True or False} for the loaded model. Empty = not measured, and nothing is hidden."""
    s = getattr(diff_repair_SRV or method_tools_SRV, 'SES', {}).get('s')          # the panel may not have connected the tabs yet
    return {k: v['efeito'] for k, v in _fe_le(_fe_nome(s)).items()}


def _fe_le(nome):
    for p in ('tables', 'old'):
        a = os.path.join(FE_PASTA, p, nome + '.json')
        if nome and os.path.exists(a):
            marca = (a, os.stat(a).st_mtime_ns)
            if FE_GUARDA.get('marca') != marca:
                with open(a, encoding='utf-8') as f:
                    FE_GUARDA.update(marca=marca, t=json.load(f))
            return FE_GUARDA['t']
    return {}
