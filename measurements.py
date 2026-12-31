# Part of live-weights (f93964b), cut to what this tool uses. https://github.com/Aero-by-AI/live-weights
import json
import os
import time
import urllib.request

import live_weights as pv


# ===== agent_sandbox =====
AQUI = os.path.dirname(os.path.abspath(__file__))
PASTA = os.path.join(AQUI, 'agent_sandbox')


def _arq(nome):
    os.makedirs(PASTA, exist_ok=True)
    return os.path.join(PASTA, nome)


def guardar_edicao(origem, dados):
    """The FULL edit of each attempt, with an identifier: it can be redone exactly from here."""
    pasta = _arq('edicoes')
    os.makedirs(pasta, exist_ok=True)
    ident = 'e%04d' % (len([a for a in os.listdir(pasta) if a.endswith('.json')]) + 1)
    with open(os.path.join(pasta, ident + '.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(id=ident, origem=origem, quando=time.strftime('%d/%m/%Y %H:%M:%S'), **dados), f, ensure_ascii=False)
    return ident


# ===== medida =====
medida_SRV = None
TOPO = 20
_MODELO = {}


def pedir(texto, max_tokens):
    """Text and tokens [(token, logprob, [(alternative, logprob)...])] of a direct answer."""
    api = medida_SRV._api()
    _MODELO[api] = medida_SRV._modelo_id(api)            # checked on every request: the cached id is only valid for the current model load
    corpo = {'model': _MODELO[api], 'messages': [{'role': 'user', 'content': texto}], 'temperature': 0, 'seed': 7, 'max_tokens': max_tokens,
             'reasoning_effort': 'none', 'cache_prompt': False, 'logprobs': True, 'top_logprobs': TOPO}
    r = json.load(urllib.request.urlopen(urllib.request.Request(api + '/v1/chat/completions', json.dumps(corpo).encode(),
                                                                pv.cabecalhos()), timeout=300))
    c = r['choices'][0]
    toks = [(t['token'], float(t['logprob']), [(a['token'], float(a['logprob'])) for a in t.get('top_logprobs', [])])
            for t in ((c.get('logprobs') or {}).get('content') or [])]
    return c['message'].get('content') or '', toks
