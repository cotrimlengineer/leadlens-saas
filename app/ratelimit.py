"""Rate limiting em memória — janela deslizante por chave (IP + rota).

Por que em memória e não Redis: o free tier roda UMA instância; um dict no
processo cobre o caso real (frear brute force de senha e abuso de upload) sem
adicionar infraestrutura. Se um dia houver múltiplas instâncias atrás de um
load balancer, trocar por Redis mantendo esta interface.

Não é defesa contra DDoS (isso é camada de infra/CDN) — é fricção contra
scripts simples e proteção do banco/CPU contra abuso acidental.
"""
from __future__ import annotations

import time
from collections import deque
from threading import Lock

# Acima disso, chaves vazias são varridas para o dict não crescer sem limite
# (cada visitante único cria uma chave; a maioria expira e fica vazia).
_SWEEP_THRESHOLD = 10_000


class SlidingWindowLimiter:
    """allow(key, max_requests, window_seconds) -> True se dentro do limite."""

    def __init__(self):
        self._hits: dict[str, deque[float]] = {}
        self._lock = Lock()

    def allow(self, key: str, max_requests: int, window_seconds: float) -> bool:
        now = time.monotonic()
        with self._lock:
            q = self._hits.setdefault(key, deque())
            cutoff = now - window_seconds
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= max_requests:
                return False
            q.append(now)
            if len(self._hits) > _SWEEP_THRESHOLD:
                self._sweep(cutoff)
            return True

    def _sweep(self, cutoff: float) -> None:
        """Drop keys whose hits all expired (called under the lock)."""
        dead = [k for k, q in self._hits.items() if not q or q[-1] <= cutoff]
        for k in dead:
            del self._hits[k]

    def reset(self) -> None:
        """Esquece tudo — usado pelos testes para isolar um teste do outro."""
        with self._lock:
            self._hits.clear()


# Instância única do processo — os middlewares e os testes usam esta.
limiter = SlidingWindowLimiter()
