# Part of live-weights (f93964b), cut to what this tool uses. https://github.com/Aero-by-AI/live-weights
import hashlib
import json
import os
import re

import live_weights as pv


# ===== answer_edit =====
AQUI = os.path.dirname(os.path.abspath(__file__))
answer_edit_PASTA = os.path.join(AQUI, 'answer_edit')
answer_edit_ARQ = os.path.join(answer_edit_PASTA, 'trocas.json')


def _answer_edit_carrega():
    os.makedirs(answer_edit_PASTA, exist_ok=True)
    if os.path.exists(answer_edit_ARQ):
        return json.load(open(answer_edit_ARQ, encoding='utf-8'))
    return {'trocas': [], 'bateria': [], 'base': {}, 'agora': {}, 'seq': 0}


# ===== steering =====
steering_PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'steering')
steering_ARQ = os.path.join(steering_PASTA, 'areas.json')


def _steering_carrega():
    os.makedirs(steering_PASTA, exist_ok=True)
    try:
        return json.load(open(steering_ARQ, encoding='utf-8'))
    except (OSError, ValueError):
        return {'areas': [], 'seq': 0}


# ===== persistent_edits =====
persistent_edits_PASTA = os.path.join(AQUI, 'persistent_edits')
persistent_edits_ARQ = os.path.join(persistent_edits_PASTA, 'injecao.json')


def _persistent_edits_carrega():
    os.makedirs(persistent_edits_PASTA, exist_ok=True)
    try:
        d = json.load(open(persistent_edits_ARQ, encoding='utf-8'))
    except (OSError, ValueError):
        d = {}
    d.setdefault('ligada', False)
    d.setdefault('itens', {})
    d.setdefault('carga', None)
    return d


# ===== partial_load =====
PROC, DRM = '/proc', '/sys/class/drm'          # the tests swap these for fake folders
QUANT = {'Q4_0', 'Q4_1', 'Q5_0', 'Q5_1', 'Q8_0', 'Q4_K', 'Q5_K', 'Q6_K', 'Q3_K', 'Q2_K', 'IQ4_NL', 'IQ4_XS'}


def _le(arq, falta=None):
    try:
        with open(arq, encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return falta


def marca(nome):
    """Zeros wherever the scale of any block reached by the 32 bytes falls (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K...)."""
    h = hashlib.sha256(nome.encode()).digest()
    return b'\0' * 4 + h[:12] + b'\0' * 12 + h[12:16]


def _json_de(parte1):
    """One record per model, next to it: two skeletons fit in the same folder."""
    return re.sub(r'\.gguf$', '', parte1) + '.esqueleto.json'


def _camada(nome):
    m = re.match(r'blk\.(\d+)\.(.+)$', nome)
    return (int(m.group(1)), re.sub(r'\.weight$', '', m.group(2))) if m else (None, nome)


def _exige_verdade(arq, tensores):
    for n, t in tensores.items():
        if t['tipo'] in QUANT and pv.amostra_disco(t, 0, 32) == marca(n):
            pv.fim(f'{arq} is a skeleton, not the real model ({n} is empty).')


def _esq(s):
    """The record of the skeleton this engine loaded, or None. Kept in the session."""
    if not hasattr(s, 'esqueleto'):
        m = _le(_json_de(f'{PROC}/{s.pid}/root{s.modelo}'))
        s.esqueleto = m if m and os.path.basename(s.modelo) in m.get('arquivos', []) and set(m['vazios']) <= set(s.tensores) else None
    return s.esqueleto


def _original(s, nome):
    """(file, position) of the part in the skeleton file, even after ajustar()."""
    t = s.tensores[nome]
    return t.get('esq') or (t['arq'], t['pos'])


def _reais(s):
    """Tensors of the real GGUF, checked one by one against the skeleton."""
    m = _esq(s)
    for a in m['real']:
        if not os.path.exists(a):
            pv.fim(f'Could not find the real model of this skeleton: {a}')
    if not hasattr(s, 'gguf_real'):
        t = {}
        for a in m['real']:
            p = pv.ler_gguf(a)
            _exige_verdade(a, p)
            t.update(p)
        for n in m['vazios']:
            if n not in t or any(t[n][k] != s.tensores[n][k] for k in ('tipo', 'dims', 'bytes')) or t[n]['pos'] + t[n]['bytes'] > os.path.getsize(t[n]['arq']):
                pv.fim(f'The real model does not match the skeleton ({n}).')
        s.gguf_real = t
    return s.gguf_real


def _alvos(s):
    """The parts that can be pulled and emptied: those raw on the GPU and those outside the layers, which the engine reads from the file."""
    return [n for n in _esq(s)['vazios'] if n in s.ende or _camada(n)[0] is None]


def _cheios(s):
    """{part: full?}. On the GPU, the state lives in the panel's per-process file (reset when the engine reloads); the first time, and
    always for a part that lives in the file, the mark answers: having it means being empty."""
    d, saida, novo = s.est.setdefault('carga', {}), {}, False
    for n in _alvos(s):
        if n in s.ende:
            if n not in d:
                d[n], novo = s.mem.ler(s.ende[n], 32) != marca(n), True
            saida[n] = d[n]
        else:
            arq, pos = _original(s, n)
            saida[n] = pv.amostra_disco({'arq': arq, 'pos': pos}, 0, 32) != marca(n)
    if novo:
        s.salvar()
    return saida


def vazias(s):
    """Empty parts on the GPU (the Editor skips them when loading an edit made on the whole model)."""
    return {n for n, c in _cheios(s).items() if not c and n in s.ende} if _esq(s) else set()


def ajustar(s):
    """To the other tabs, the original of a part is its file. For a part pulled to the GPU, the original becomes the real GGUF.
    If that is not reachable, the original becomes a path that does not exist: reading fails with a clear message, and nothing writes zeros by mistake.
    Never raises: whatever goes wrong shows up in the tab."""
    s.carga_erro = ''
    try:
        if not _esq(s):
            return
        cheios = _cheios(s)
        puxadas = [n for n, c in cheios.items() if c and n in s.ende]
        try:
            r = _reais(s) if puxadas else {}
        except (Exception, SystemExit) as e:
            s.carga_erro = pv._erro(e)
            r = {n: {'arq': _esq(s)['real'][0] + ' (the real model of this skeleton is not reachable)', 'pos': 0} for n in puxadas}
        puxadas = set(puxadas)
        for n in _esq(s)['vazios']:
            esq = _original(s, n)
            arq, pos = (r[n]['arq'], r[n]['pos']) if n in puxadas else esq
            s.tensores[n].update(esq=esq, arq=arq, pos=pos)
    except (Exception, SystemExit) as e:
        s.carga_erro = pv._erro(e)
