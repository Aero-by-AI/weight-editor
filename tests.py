"""Tests without a model: small files made on the spot. Run: python tests.py"""
import glob
import json
import os
import shutil
import struct
import tempfile
import threading
import time
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import numpy as np

import live_weights as pv
import measurements
import tabs
import model_tabs
import live_weights_server as srv



class Testes(unittest.TestCase):
    def test_gravacao_nao_passa_do_bloco(self):
        """Imitates amdgpu: two blocks out of order, and each 4 KB request copied in a straight line from its first byte."""
        B = 4 * 4096
        fisica, onde = bytearray(3 * B), {0: 0, 1: 2 * B}                                      # block 1 of the tensor is not the next one: the neighbor lives there
        def pedacos(end, n):
            while n:
                k = min(n, 4096)
                if k == 4096:
                    yield onde[end // B] + end % B, k                                           # the defect: does not see the end of the block
                else:
                    a = min(k, B - end % B)
                    yield onde[end // B] + end % B, a
                    if k > a:
                        yield onde[end // B + 1], k - a
                end, n = end + k, n - k
        def pwrite(fd, d, end):
            q = 0
            for p, k in pedacos(end, len(d)):
                fisica[p:p + k] = d[q:q + k]
                q += k
            return q
        m = pv.Memoria.__new__(pv.Memoria)
        m.fd = -1
        with patch.object(pv.os, 'pwrite', pwrite), patch.object(pv.os, 'pread', lambda fd, n, end: b''.join(fisica[p:p + k] for p, k in pedacos(end, n))):
            for ini, n in ((0, 2 * B), (100, 2 * B - 100), (B - 3096, 4096), (B - 5000, 9001), (B - 10, 20), (B - 1, 4097), (7, 3)):
                fisica[:] = b'v' * len(fisica)
                d = bytes(i % 251 for i in range(n))
                m.gravar(ini, d)
                self.assertEqual(fisica[B:2 * B], b'v' * B, ('the neighbor changed', ini, n))
                peca = fisica[:B] + fisica[2 * B:]
                self.assertEqual(bytes(peca), b'v' * ini + d + b'v' * (2 * B - ini - n), (ini, n))
                self.assertEqual(m.ler(ini, n), d)
T = 'output.weight'
VOC, DIM = 99, 8
PODADA = 'blk.44.ffn_down_shexp.weight'


class Memoria:
    ao_gravar, proibido = None, ()

    def __init__(self, dados):
        self.b = bytearray(dados)

    def ler(self, end, n):
        return bytes(self.b[end:end + n])

    def gravar(self, end, dados):
        if self.ao_gravar:
            self.ao_gravar(end, len(dados))
        self.b[end:end + len(dados)] = dados


class teste_unificacao_Sessao(pv.Sessao):
    def __init__(self, pasta, voc=None, tipo='F32', dim=None):
        voc, dim = voc or VOC, dim or DIM
        rng, formas_t = np.random.default_rng(3), {T: [dim, voc], 'blk.44.ffn_down_shexp.weight': [16, 12], 'blk.45.ffn_down_shexp.weight': [16, 12],
                                                   'blk.3.attn_output.weight': [8, 12], 'blk.0.ssm_out.weight': [8, 12], 'blk.0.ffn_down_exps.weight': [4, 3, 8]}
        arq, pos, self.tensores, self.ende, partes = os.path.join(pasta, 'falso.gguf'), 0, {}, {}, []
        for nome, d in formas_t.items():
            n = int(np.prod(d))
            x = rng.standard_normal(n).astype('<f4')
            if nome == T and tipo == 'F32':
                x[(voc - 17) * dim:] *= .05                                          # probes: words that never reach the 20 most likely
            q, b = tipo if nome == T else 'F32', x.tobytes()
            if q == 'Q8_0':                                                           # real bytes of the format: scale f2 + 32 int8
                bl = np.zeros(n // 32, pv.Q8)
                bl['d'], bl['q'] = .01, rng.integers(-127, 128, (n // 32, 32))
                b = bl.tobytes()
            elif q != 'F32':                                                        # the others: only the bytes matter for ownership
                e, tam = pv.LEITURA[q]
                b = rng.integers(0, 256, -(-n // e) * tam, np.uint8).tobytes()
            partes.append(b)
            self.tensores[nome] = {'dims': d, 'tipo': q, 'arq': arq, 'pos': pos, 'bytes': len(b), 'n': n}
            self.ende[nome] = pos
            pos += len(b)
        with open(arq, 'wb') as f:
            f.write(b''.join(partes))
        self.disco = b''.join(partes)
        self.pid, self.inicio, self.modelo, self.motor, self.porta = 1, '1', arq, 'gufo', 8091
        self.mem, self.arq_estado = Memoria(self.disco), os.path.join(pasta, 'estado.json')
        self.est = {'inicio': '1', 'modelo': arq, 'editados': {}, 'ende': self.ende}

    def linha(self, i, nome=T):
        return pv.ler_faixa(self, nome, i * self.tensores[nome]['dims'][0], self.tensores[nome]['dims'][0])

    def igual(self, nome=None):
        """Is memory equal to disk (the tensor, or everything)?"""
        return pv.difere(self, nome) == 0 if nome else bytes(self.mem.b) == self.disco


def _h(texto, pos):
    return np.random.default_rng(zlib.crc32(f'{texto}|{pos}'.encode())).standard_normal(DIM) * 1.5


class teste_unificacao_Base(unittest.TestCase):
    def usa(self, **k):
        """Another fake session (larger vocabulary, quantized tensor)."""
        self.s = srv.SES['s'] = teste_unificacao_Sessao(self.pasta, **k)
        self.s.mem.ao_gravar = srv._gancho
        return self.s

    def setUp(self):
        self.pasta = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.pasta, True)
        s = self.usa()
        pv.DONO = None
        srv.HIST.clear()
        ps = [patch.object(srv, 'sessao', lambda: self.s), patch.object(srv, 'DIARIO', self.pasta + '/diario.jsonl'), patch.object(srv, 'ENSAIO_ARQ', self.pasta + '/ensaio.json'),
              patch.object(srv, 'CONCEITOS', self.pasta + '/conceitos'), patch.object(measurements, 'pedir', self.pedir), patch.object(srv, '_pedir', self.pedir_curto),
              patch.object(pv, 'fim', self.fim)]
        ps += [patch.object(m, k, srv) for m in (pv, tabs, model_tabs, measurements) for k in dir(m) if k == 'SRV' or k.endswith('_SRV')]
        for m in (pv, tabs, model_tabs, measurements):
            for k in [k for k in dir(m) if k == 'PASTA' or k.endswith('_PASTA')]:
                p = os.path.join(self.pasta, m.__name__ + k)
                os.makedirs(p)
                ps.append(patch.object(m, k, p))
        for p in ps:
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        self.espera()

    @staticmethod
    def fim(msg):
        e = SystemExit(1)
        e.msg = msg
        raise e

    @staticmethod
    def poe(arq, dado):
        os.makedirs(os.path.dirname(arq), exist_ok=True)
        with open(arq, 'w', encoding='utf-8') as f:
            json.dump(dado, f)

    @staticmethod
    def le(arq):
        with open(arq, encoding='utf-8') as f:
            return json.load(f)

    def pedir(self, texto, n):
        W, toks = np.array([self.s.linha(i) for i in range(VOC)], np.float64), []
        for p in range(n):
            z = W @ _h(texto, p)
            lp = z - np.log(np.exp(z - z.max()).sum()) - z.max()
            o = np.argsort(-lp, kind='stable')[:20]
            toks.append((f't{o[0]:02d}', float(lp[o[0]]), [(f't{i:02d}', float(lp[i])) for i in o]))
        return ''.join(t[0] for t in toks), toks

    def pedir_curto(self, texto, n):
        return {'choices': [{'message': {'content': self.pedir(texto, 2)[0]}}]}

    def espera(self):
        for _ in range(3000):
            if pv.DONO is None:
                return
            time.sleep(0.01)
        self.fail('the reservation got stuck: ' + pv.ocupado())

    def recusa(self, fn, *trechos):
        with self.assertRaises(SystemExit) as c:
            fn()
        for t in trechos:
            self.assertIn(t, c.exception.msg)
        return c.exception.msg

    def segura(self, rota, q, alvo, nome):
        """Starts the real job through the route, with its core (alvo.nome) held until the returned event is set."""
        segue, entrou = threading.Event(), threading.Event()

        def miolo(*a, **k):
            entrou.set()
            segue.wait(20)
        p = patch.object(alvo, nome, miolo)
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(segue.set)
        rota(None, q)
        self.assertTrue(entrou.wait(10))
        return segue


class Passo2(teste_unificacao_Base):
    H = np.array([1., -.5, .3, .8, -.2, .6, .1, -.9])

    def troca_pronta(self, *alvos):
        os.makedirs(tabs.answer_edit_PASTA + '/estados', exist_ok=True)
        ts = []
        for i, a in enumerate(alvos):
            np.save(tabs._estado_arq(f't{i}_0'), np.roll(self.H, i))
            ts.append({'id': f't{i}', 'pergunta': f'p{i}', 'original': 'o', 'nova': 'n', 'ligada': False, 'estados': [{'id': f't{i}_0', 'pos': 0, 'alvo': a, 'ref': 1, 'erro': 0}]})
        self.poe(tabs.answer_edit_ARQ, {'trocas': ts, 'bateria': [], 'base': {'T:' + t['id']: 'o' for t in ts}, 'agora': {}, 'seq': len(ts)})

    def area_pronta(self, *toks):
        for i, _ in enumerate(toks):
            np.save(f'{tabs.steering_PASTA}/ar{i}_a.npy', self.H)
        self.poe(tabs.steering_ARQ, {'areas': [{'id': f'ar{i}', 'nome': f'area {i}', 'tok': t, 'beta': 2.0, 'pronta': True, 'ligada': False} for i, t in enumerate(toks)], 'seq': len(toks)})

    def liga(self, i, on=1):
        tabs.answer_edit_r_ligar(None, {'id': f't{i}', 'ligada': on})
        self.espera()

    def dono(self, nome=T):
        return pv.livro(self.s).get(nome, {})

    def mudou(self, *linhas):
        """Only these rows of output.weight differ from disk."""
        d = self.s.tensores[T]
        fora = [i for i in range(VOC) if not np.array_equal(self.s.linha(i), pv.ler_disco(d, i * DIM, DIM))]
        self.assertEqual(fora, sorted(linhas))

    def por(self, linha, valor=5, t=T):
        return srv.executa('por', {'t': t, 'linha': linha, 'coluna': 2, 'valor': valor})

    def poda(self, on):
        tabs.expert_pruning_r_ligar(None, {'id': 'leve', 'ligada': on})
        self.espera()

    def test_estado_antigo_sem_registro(self):
        for nota, aba in [('poda: leve', 'Poda'), ('receita: calma', 'Receitas'), ('troca de respostas: 1 ligada(s)', 'Troca'), ('areas ligadas: x', 'Áreas'), ('mul 0 on whole tensor', 'Editor')]:
            self.s.est.pop('posse', None)
            self.s.est['editados'] = {PODADA: ['23/12 10:00:00 ' + nota]}
            self.assertEqual(self.dono(PODADA), {aba: [[0, 12]]})

    def test_posse_sobrevive_ao_reinicio_do_servico(self):
        self.por(5)
        self.s.est = self.le(self.s.arq_estado)
        self.assertEqual(self.dono(), {'Editor': [[5, 6]]})

    def test_erro_do_editor_nao_deixa_posse(self):
        self.por(20)
        self.recusa(lambda: srv.executa('linha_vetor', {'t': T, 'itens': [{'linha': 5, 'vetor': [1, 2]}]}), 'the vector has 2 values')
        self.assertEqual(self.dono(), {'Editor': [[20, 21]]})

    def test_editor_todas_as_escritas(self):
        srv.executa('op', {'t': T, 'op': 'escala', 'valor': 2, 'linha': 3})
        srv.executa('linha_vetor', {'t': T, 'itens': [{'linha': 4, 'vetor': [1] * 8}]})
        self.assertEqual(self.dono(), {'Editor': [[3, 5]]})
        srv.executa('copiar', {'t': 'blk.0.ffn_down_exps.weight', 'bloco_o': 1, 'bloco_d': 2})
        self.assertEqual(self.dono('blk.0.ffn_down_exps.weight'), {'Editor': [[6, 9]]})
        srv.executa('por', {'t': 'blk.0.ssm_out.weight', 'linha': 1, 'coluna': 1, 'valor': float(self.s.linha(1, 'blk.0.ssm_out.weight')[1])})
        self.assertEqual(self.dono('blk.0.ssm_out.weight'), {})                     # nothing changed: nothing taken
        for _ in range(3):
            srv.executa('desfazer', {})
        self.assertTrue(self.s.igual() and not pv.livro(self.s))


class Passo4(Passo2):
    """Review fixes. Inherits only the helpers: the Passo2 tests do not run again (load_tests, at the end)."""

    def suja(self, nome, *linhas):
        """Changes bytes of the rows directly in memory, as an edit would."""
        t = self.s.tensores[nome]
        lb = t['bytes'] // (t['n'] // t['dims'][0])
        for i in linhas:
            p = self.s.ende[nome] + i * lb
            self.s.mem.b[p + 1] ^= 0x55

    def fora(self, nome=T):
        return [i for a, b in pv.diferentes(self.s, nome, pv._tudo(self.s, nome)) for i in range(a, b)]

    # ------------------------------------------------ A. trial

    def ensaio(self, seg):
        srv._gravar_conceito({'nome': 'c', 'alvo': [[0, 1]], 'acaso': [[], [], []]})
        real = threading.Timer
        with patch.object(srv.threading, 'Timer', lambda s, f, a=(): real(seg, f, a)):
            srv.executa('conceito_ensaio', {'nome': 'c', 'forca': 0.5, 'segundos': 60})

    def test_fim_de_um_ensaio_nao_solta_o_outro(self):
        self.ensaio(60)
        velha = srv.ENSAIO['ficha']
        srv.ENSAIO['timer'].cancel()
        srv._fim_ensaio(velha)
        self.ensaio(60)
        nova = srv.ENSAIO['ficha']
        srv._fim_ensaio(velha)                                                      # arrived late
        self.assertIs(pv.DONO, nova)
        self.assertTrue(srv.ENSAIO['info'] and os.path.exists(srv.ENSAIO_ARQ) and not self.s.igual())
        srv.ENSAIO['timer'].cancel()
        srv._fim_ensaio(nova)
        self.assertTrue(self.s.igual() and pv.DONO is None)

    def test_ensaio_que_falha_ao_armar_solta(self):
        srv._gravar_conceito({'nome': 'c', 'alvo': [[0, 1]], 'acaso': [[], [], []]})
        for alvo in ('_forca', '_diario'):
            with patch.object(srv, alvo, side_effect=ValueError('x')), self.assertRaises(ValueError):
                srv.executa('conceito_ensaio', {'nome': 'c', 'forca': 0.5, 'segundos': 60})
            self.assertEqual((pv.ocupado(), srv.ENSAIO['info']), ('', None))

    # ------------------------------------------------ B. grader

    # ------------------------------------------------ ownership

    def quantizado(self, tipo, dim):
        s = self.usa(tipo=tipo, dim=dim, voc=40)
        disco = bytes(s.mem.b)
        self.assertEqual(self.fora(), [])
        for aba, ls in (('Troca', [3, 4, 30]), ('Editor', [6, 12])):
            pv.tomar(s, aba, T, pv.trechos(ls))
            self.suja(T, *ls[:-1])                                                  # the last one of each stays equal to disk
            s.marcar(T, 'x')
        self.assertEqual(self.fora(), [3, 4, 6])
        pv.aparar(s, 'Editor', T)
        self.assertEqual(self.dono(), {'Troca': [[3, 5], [30, 31]], 'Editor': [[6, 7]]})
        lb = s.tensores[T]['bytes'] // 40
        self.assertEqual(srv._fora_dos_outros(s, T, 0, s.tensores[T]['bytes'], self.dono()), [[0, 3 * lb], [5 * lb, 30 * lb], [31 * lb, 40 * lb]])
        with srv.Operacao(s, 'op', {'t': T}):                                       # Editor operation on row 8, keeping the whole tensor for undo
            pv.tomar(s, 'Editor', T, [[8, 9]])
            srv._gancho(s.ende[T], s.tensores[T]['bytes'])
            self.suja(T, 8)
            s.marcar(T, 'y')
        self.assertEqual(self.fora(), [3, 4, 6, 8])
        pv.devolver(s, 'Troca', T, so=[[3, 4]])                                  # the swap changes after the operation
        srv.executa('desfazer', {})
        self.assertEqual((self.fora(), self.dono()), ([4, 6], {'Troca': [[4, 5], [30, 31]], 'Editor': [[6, 7]]}))      # row 3 does not come back
        pv.devolver(s, 'Troca', T)
        pv.devolver(s, 'Editor', T)
        self.assertEqual((bytes(s.mem.b), s.est['editados'], self.dono()), (disco, {}, {}))

    def test_conceito_confere_uma_vez_por_tensor(self):
        lista = [[0, e] for e in range(8)]
        with srv.TRAVA:
            srv._contribuicao(self.s, lista, .5, 'c')
            with patch.object(pv, 'aparar', wraps=pv.aparar) as m:
                srv._contribuicao(self.s, lista[:3], 1, 'c')
        self.assertEqual(m.call_count, 1)
        self.assertEqual(self.dono('blk.0.ffn_down_exps.weight'), {'Editor': [[9, 24]]})

    # ------------------------------------------------ reservation


class VerificarRestauracao(teste_unificacao_Base):
    """The three results are independent, and missing evidence never counts as a pass."""
    SSM = 'blk.0.ssm_out.weight'

    def setUp(self):
        super().setUp()
        for p in (patch.object(srv, 'RESTAURO', self.pasta + '/restore_check'), patch.object(srv, '_restauro_carga', lambda: (self.s.pid, self.s.inicio))):
            p.start()
            self.addCleanup(p.stop)

    def ve(self):
        antes = bytes(self.s.mem.b)
        r = srv.executa('restauro_verificar', {})
        self.assertEqual(bytes(self.s.mem.b), antes)                                                    # read only
        self.assertIsNone(pv.DONO)
        return r

    def tres(self, r):
        return tuple(r[k]['veredito'] for k in ('pesos', 'saida', 'estado'))

    def edita(self, t=T, v=3):
        srv.executa('op', {'t': t, 'op': 'escala', 'v': v, 'alcance': 'tensor'})

    def test_referencia_recusa_tensor_tocado_ilegivel(self):
        self.edita()
        srv.executa('restaurar', {'t': 'tudo'})
        with patch.object(pv, 'difere', side_effect=OSError('unreadable')), patch.object(srv, '_restauro_mede', return_value=[]) as medir:
            self.recusa(lambda: srv.executa('restauro_referencia', {}), 'could not be checked', 'was not saved')
            medir.assert_not_called()
        self.assertFalse(os.path.exists(srv.RESTAURO))

    def test_coluna_fora_da_linha_nao_grava(self):
        """A column past the end of the row is another row's number: it is refused, and nothing is written or claimed."""
        largura, antes = self.s.tensores[T]['dims'][0], bytes(self.s.mem.b)
        for coluna in (-1, largura):
            self.recusa(lambda: srv.executa('por', {'t': T, 'linha': 1, 'coluna': coluna, 'valor': 3}), f'column ranges from 0 to {largura - 1}')
            self.assertEqual((bytes(self.s.mem.b), self.s.est['editados']), (antes, {}))
        srv.executa('por', {'t': T, 'linha': 1, 'coluna': largura - 1, 'valor': 3})
        self.assertNotEqual(bytes(self.s.mem.b), antes)

    def test_sem_edicao_e_sem_referencia_nao_aprova(self):
        r = self.ve()
        self.assertEqual(self.tres(r), ('sem evidencia', 'sem evidencia', 'falhou' if not os.path.exists(self.s.arq_estado) else 'ok'))
        self.assertEqual(r['saida']['motivo'], 'sem referencia')

    def test_editado_falha_nos_tres_e_restaurado_passa_nos_tres(self):
        g = srv.executa('restauro_referencia', {})
        self.assertEqual((g['perguntas'], g['estaveis']), (4, 4))
        self.edita()
        r = self.ve()
        self.assertEqual(self.tres(r), ('falhou', 'falhou', 'falhou'))
        self.assertEqual(r['pesos']['diferentes'][0]['tensor'], T)
        srv.executa('restaurar', {'t': 'tudo'})
        r = self.ve()
        self.assertEqual(self.tres(r), ('ok', 'ok', 'ok'))
        self.assertEqual((r['pesos']['iguais'], r['pesos']['conferidos'], r['saida']['mesma_carga']), (1, 1, True))

    def test_conceito_antigo_salvo_so_reprova_o_estado(self):
        srv.executa('restauro_referencia', {})
        self.edita()
        srv.executa('restaurar', {'t': 'tudo'})
        self.s.est['conceitos'] = {'praca': 0.5}
        self.s.salvar()
        r = self.ve()
        self.assertEqual(self.tres(r), ('ok', 'ok', 'falhou'))
        self.assertEqual(r['estado']['sobras'], {'conceitos': ['praca']})

    def test_disco_e_memoria_discordam(self):
        self.edita(self.SSM)
        srv.executa('restaurar', {'t': 'tudo'})
        self.s.est['conceitos'] = {'c': 0.5}                                                           # in memory, never saved
        r = self.ve()
        self.assertEqual((r['estado']['veredito'], r['estado']['motivo'], r['estado']['difere']), ('falhou', 'memoria e disco', ['conceitos']))

    def test_estado_ilegivel(self):
        self.edita(self.SSM)
        srv.executa('restaurar', {'t': 'tudo'})
        open(self.s.arq_estado, 'w').write('{"ini')
        self.assertEqual(self.ve()['estado']['motivo'], 'ilegivel')

    def test_byte_trocado_depois_de_restaurar(self):
        srv.executa('restauro_referencia', {})
        self.edita(self.SSM)
        srv.executa('restaurar', {'t': 'tudo'})
        self.s.mem.b[self.s.ende[self.SSM]] ^= 1                                                       # the edited mark does not see this
        r = self.ve()
        self.assertEqual(self.tres(r), ('falhou', 'ok', 'ok'))                                          # this tensor plays no part in the fake model
        self.assertEqual(r['pesos']['diferentes'], [{'tensor': self.SSM, 'bytes': 1}])

    def test_tensor_que_nao_deu_para_ler_nao_passa(self):
        self.edita(self.SSM)
        srv.executa('restaurar', {'t': 'tudo'})
        with patch.object(pv, 'difere', side_effect=OSError('sumiu')):
            r = self.ve()
        self.assertEqual((r['pesos']['veredito'], len(r['pesos']['nao_lidos'])), ('sem evidencia', 1))

    def test_a_lista_dos_editados_sobrevive_a_reabertura(self):
        self.edita(self.SSM)
        srv.executa('restaurar', {'t': 'tudo'})
        self.s.est = self.le(self.s.arq_estado)
        r = self.ve()
        self.assertEqual((r['pesos']['veredito'], r['pesos']['iguais'], r['estado']['veredito']), ('ok', 1, 'ok'))

    def test_referencia_so_com_o_original(self):
        self.edita()
        self.recusa(lambda: srv.executa('restauro_referencia', {}), 'original model')
        srv.executa('restaurar', {'t': 'tudo'})
        self.s.mem.b[0] ^= 1
        self.recusa(lambda: srv.executa('restauro_referencia', {}), 'was not saved')
        self.assertFalse(os.path.exists(srv.RESTAURO))
        self.assertIsNone(pv.DONO)

    def test_pergunta_que_nao_se_repete_fica_fora(self):
        srv.executa('restauro_referencia', {})
        arq = glob.glob(srv.RESTAURO + '/*.json')[0]
        d = self.le(arq)
        d['r2'][0]['texto'] = 'outra'
        self.poe(arq, d)
        s = self.ve()['saida']
        self.assertEqual((s['veredito'], [c['resultado'] for c in s['casos']]), ('ok', ['instavel', 'igual', 'igual', 'igual']))
        for x in d['r2']:
            x['texto'] = 'outra'
        self.poe(arq, d)
        s = self.ve()['saida']
        self.assertEqual((s['veredito'], s['motivo']), ('sem evidencia', 'instavel'))

    def test_so_as_chances_mudaram(self):
        a = [{'texto': 'x', 'chances': [['x', -.1]]}]
        r = srv._restauro_compara({'perguntas': ['p'], 'r1': a, 'r2': a}, [{'texto': 'x', 'chances': [['x', -.2]]}])
        self.assertEqual((r['veredito'], r['casos'][0]['resultado']), ('falhou', 'chances'))

    def test_referencia_de_outro_arquivo_nao_serve(self):
        srv.executa('restauro_referencia', {})
        os.utime(self.s.modelo, (1, 1))
        self.assertEqual(self.ve()['saida']['motivo'], 'referencia de outro arquivo')

    def test_motor_fora_nao_derruba_os_outros(self):
        srv.executa('restauro_referencia', {})
        self.edita(self.SSM)
        srv.executa('restaurar', {'t': 'tudo'})
        with patch.object(measurements, 'pedir', side_effect=OSError('recusou')):
            r = self.ve()
        self.assertEqual((self.tres(r), r['saida']['motivo']), (('ok', 'sem evidencia', 'ok'), 'motor'))

    def test_ocupado_recusa_e_edicao_nao_entra_no_meio(self):
        f = pv.pegar('Poda', 'medida')
        self.recusa(lambda: srv.executa('restauro_verificar', {}), 'Poda')
        pv.soltar(f)
        visto = []

        def espia(texto, n):
            visto.append(self.recusa(lambda: self.edita(self.SSM), 'Restore check'))
            return self.pedir(texto, n)
        with patch.object(measurements, 'pedir', espia):
            srv.executa('restauro_referencia', {})
        self.assertEqual(len(visto), 8)

    def test_edicao_persistente_vira_aviso(self):
        self.edita(self.SSM)
        srv.executa('restaurar', {'t': 'tudo'})
        self.poe(tabs.persistent_edits_ARQ, {'ligada': True, 'itens': {'a': 1, 'b': 0}, 'carga': None})
        e = self.ve()['estado']
        self.assertEqual((e['veredito'], e['fixas']), ('ok', ['a']))

    def test_restaurar_tudo_parado_no_meio_guarda_o_conceito(self):
        self.edita(self.SSM)
        self.edita('blk.3.attn_output.weight')
        self.s.est['conceitos'] = {'c': 0.5}
        self.s.salvar()
        de_verdade, vez = pv.posse_restaurar, []

        def quebra(s, n):
            vez.append(n)
            if len(vez) == 2:
                pv.fim('stopped')
            de_verdade(s, n)
        with patch.object(pv, 'posse_restaurar', quebra):
            self.recusa(lambda: srv.executa('restaurar', {'t': 'tudo'}), 'stopped')
        d = self.le(self.s.arq_estado)
        self.assertEqual((d.get('conceitos'), len(d['editados'])), ({'c': 0.5}, 1))
        srv.executa('restaurar', {'t': 'tudo'})
        d = self.le(self.s.arq_estado)
        self.assertEqual((d.get('conceitos'), d['editados'], d['posse'], self.s.igual()), (None, {}, {}, True))


def _faz_gguf(caminho, tensores, alin=32):
    """A real GGUF v3, small: {name: (dims, type, bytes)}."""
    tx = lambda s: struct.pack('<Q', len(s)) + s.encode()
    cab, dados = b'GGUF' + struct.pack('<IQQ', 3, len(tensores), 1) + tx('general.name') + struct.pack('<I', 8) + tx('fake'), b''
    for n, (dims, tipo, b) in tensores.items():
        cab += tx(n) + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims) + struct.pack('<IQ', pv.NUM_TIPO[tipo], len(dados))
        dados += b + bytes(-len(b) % alin)
    with open(caminho, 'wb') as f:
        f.write(cab + bytes(-len(cab) % alin) + dados)


class Exportar(teste_unificacao_Base):
    """The edit goes to the right place in the file and no other byte changes. A model in three parts, with real GGUF files."""
    A, B, C = 'blk.0.attn_output.weight', 'blk.1.ssm_out.weight', 'blk.2.attn_output.weight'

    def setUp(self):
        super().setUp()
        rng, s = np.random.default_rng(8), self.s
        self.orig = os.path.join(self.pasta, 'orig')
        os.makedirs(self.orig)
        q8 = np.zeros(48, pv.Q8)
        q8['d'], q8['q'] = .01, rng.integers(-127, 128, (48, 32))
        f32 = lambda n: rng.standard_normal(n).astype('<f4').tobytes()
        partes = [{self.A: ([128, 12], 'Q8_0', q8.tobytes()), 'blk.0.x.weight': ([7], 'F32', f32(7))},
                  {'blk.1.y.weight': ([33], 'F32', f32(33)), self.B: ([32, 12], 'F32', f32(384)), 'blk.1.z.weight': ([5], 'F32', f32(5))}, {self.C: ([32, 12], 'F32', f32(384))}]
        self.arqs = [os.path.join(self.orig, f'mod-0000{i}-of-00003.gguf') for i in (1, 2, 3)]
        s.tensores, s.ende, mem = {}, {}, b''
        for a, p in zip(self.arqs, partes):
            _faz_gguf(a, p)
            for n, t in pv.ler_gguf(a).items():
                s.tensores[n], s.ende[n] = t, len(mem)
                mem += pv.amostra_disco(t, 0, t['bytes'])
        s.modelo, s.mem.b[:] = self.arqs[0], mem
        s.est.update(ende=s.ende, editados={}, posse={}, modelo=s.modelo)
        self.antes = [Path(a).read_bytes() for a in self.arqs]
        self.copias = os.path.join(self.pasta, 'copias')
        for p in (patch.object(srv, 'COPIAS', self.copias), patch.object(srv, 'EXP_FOLGA', 0), patch.object(srv, 'EDICOES', self.pasta + '/edicoes'),
                  patch.object(pv, 'arquivos_do_modelo', lambda pid, m: list(self.arqs)), patch.object(model_tabs, 'method_tools_SRV', srv)):
            p.start()
            self.addCleanup(p.stop)

    def edita(self, t, v=2):
        srv.executa('op', {'t': t, 'op': 'escala', 'v': v, 'alcance': 'tensor'})

    def vai(self, modo, nome=''):
        srv.executa('exportar', {'modo': modo, 'nome': nome})
        for _ in range(2000):
            if not srv.EXP_JOB['rodando']:
                return srv.EXP_JOB
            time.sleep(.005)
        self.fail('the export did not finish')

    def certo(self, arqs):
        """Each tensor in the file == memory, and every byte outside the tensors == original."""
        for a, velho in zip(arqs, self.antes):
            b = bytearray(Path(a).read_bytes())
            self.assertEqual(len(b), len(velho))
            for n, t in pv.ler_gguf(a).items():
                self.assertEqual(bytes(b[t['pos']:t['pos'] + t['bytes']]), self.s.mem.ler(self.s.ende[n], t['bytes']), n)
                b[t['pos']:t['pos'] + t['bytes']] = velho[t['pos']:t['pos'] + t['bytes']]
            self.assertEqual(bytes(b), velho)

    def da_copia(self, nome):
        return [os.path.join(self.copias, nome, f'{nome}-0000{i}-of-00003.gguf') for i in (1, 2, 3)]

    def intacto(self):
        self.assertEqual([Path(a).read_bytes() for a in self.arqs], self.antes)

    def test_new_copy(self):
        self.edita(self.A)
        self.edita(self.B)
        j = self.vai('nova', 'my copy')
        self.assertEqual((j['erro'], j['feito']['tensores'], j['feito']['arquivo']), ('', 2, self.da_copia('my-copy')[0]))
        self.certo(self.da_copia('my-copy'))
        self.intacto()
        self.assertEqual(set(self.s.est['editados']), {self.A, self.B})
        self.assertEqual(os.listdir(self.copias), ['my-copy'])
        self.assertIn('already a copy', self.vai('nova', 'my copy')['erro'])

    def test_update_writes_only_what_changed(self):
        self.edita(self.A)
        self.vai('nova', 'c')
        inodes = [os.stat(a).st_ino for a in self.da_copia('c')]
        srv.executa('restaurar', {'t': self.A})
        self.edita(self.C, 3)
        self.assertEqual(self.vai('copia', 'c')['erro'], '')
        self.certo(self.da_copia('c'))
        self.intacto()
        self.assertEqual(inodes, [os.stat(a).st_ino for a in self.da_copia('c')])
        f = self.le(os.path.join(self.copias, 'c', srv.EXP_FICHA))
        self.assertEqual((f['tensores'], 'incompleta' in f), ([self.C], False))

    def test_update_refuses_another_layout(self):
        self.edita(self.A)
        self.vai('nova', 'c')
        ruim = self.da_copia('c')[1]
        with open(ruim, 'ab') as f:
            f.write(b'x')
        antes = [Path(a).read_bytes() for a in self.da_copia('c')]
        self.edita(self.B)
        self.assertIn('same layout', self.vai('copia', 'c')['erro'])
        self.assertEqual(antes, [Path(a).read_bytes() for a in self.da_copia('c')])

    def test_into_the_model_and_back(self):
        srv.executa('por', {'t': self.B, 'coluna': 1, 'linha': 1, 'bloco': 0, 'valor': 9})
        srv.executa('salvar', {'nome': 'old'})
        srv.executa('restaurar', {'t': 'tudo'})
        self.edita(self.B)
        self.edita(self.C)
        j = self.vai('modelo')
        self.assertEqual(j['erro'], '')
        self.certo(self.arqs)
        self.assertEqual((self.s.est['editados'], srv.HIST), ({}, []))
        self.recusa(lambda: srv.executa('carregar', {'nome': 'old'}), 'no longer fits')
        srv.executa('carregar', {'nome': j['feito']['volta']})                        # the memory goes back to the original
        self.assertEqual(self.vai('modelo')['erro'], '')                              # and so does the file
        self.intacto()
        srv.executa('carregar', {'nome': 'old'})                                    # with the file back, the old edit fits again

    def test_failure_midway_puts_the_file_back(self):
        self.edita(self.A)
        self.edita(self.C)
        de_verdade, vez = pv.exportar_tensor, []

        def quebra(s, n, f):
            vez.append(n)
            if len(vez) == 2:
                f.seek(s.tensores[n]['pos'])
                f.write(b'junk')
                raise OSError('disk')
            return de_verdade(s, n, f)
        with patch.object(pv, 'exportar_tensor', quebra):
            self.assertIn('disk', self.vai('modelo')['erro'])
        self.intacto()
        self.assertEqual((set(self.s.est['editados']), srv._exp_le(self.pasta + '/edicoes/written.json', []), glob.glob(self.pasta + '/edicoes/*.pvz')), ({self.A, self.C}, [], []))

    def test_read_only_refuses_and_leaves_no_trace(self):
        self.edita(self.A)
        with patch.object(srv, '_exp_gravavel', lambda a: None):
            self.assertIn('read-only', self.vai('modelo')['erro'])
        self.intacto()
        self.assertFalse(os.path.exists(self.pasta + '/edicoes'))

    def test_new_copy_failure_removes_the_partial(self):
        self.edita(self.A)
        with patch.object(pv, 'copiar_em_volta', side_effect=OSError('full')):
            self.assertIn('full', self.vai('nova', 'c')['erro'])
        self.assertEqual(os.listdir(self.copias), [])

    def test_corrupted_write_is_caught(self):
        self.edita(self.A)
        de_verdade = pv.exportar_tensor
        with patch.object(pv, 'exportar_tensor', lambda s, n, f: de_verdade(s, n, f) ^ 1):
            self.assertIn('does not match', self.vai('nova', 'c')['erro'])
        self.assertEqual(os.listdir(self.copias), [])

    def test_nothing_edited_no_space_and_busy(self):
        self.assertIn('Nothing edited', self.vai('nova', 'c')['erro'])
        self.edita(self.A)
        with patch.object(srv, 'EXP_FOLGA', 1 << 60):
            self.assertIn('Not enough disk space', self.vai('nova', 'c')['erro'])
        with pv.reserva('Pulse', 'measuring'):
            self.assertIn('Pulse', self.vai('nova', 'c')['erro'])
        self.recusa(lambda: srv.executa('exportar', {'modo': 'nova', 'nome': '../'}), 'name')
        self.assertIn('exportar', srv.SO_DONO)
        e = srv.executa('exportar_estado', {})
        self.assertEqual((e['editados'], e['gravavel'], e['copias']), (1, True, []))


if __name__ == '__main__':
    unittest.main(warnings='ignore')
