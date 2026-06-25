# CLAUDE.md — Leadlens SaaS

## O que é esse projeto

Leadlens é um SaaS de lead scoring com explicabilidade (XAI) para o mercado
brasileiro. O cliente (gerente de vendas / marketing, NÃO técnico) sobe um CSV
de leads, mapeia suas colunas, treina um modelo, e vê os leads ranqueados de
hot → cold com a explicação SHAP de cada score — tudo no navegador, sem instalar
nada.

O motor de scoring já existe e foi validado como template vendido no Gumroad.
Esse projeto transforma esse motor em SaaS multi-tenant.

## Stack (decidido, não mudar sem discutir)

| Camada | Tecnologia | Por quê |
|---|---|---|
| Backend / API | FastAPI | Já dominamos; async; OpenAPI grátis |
| Frontend | Jinja2 + HTMX | Server-side rendering, sem React; HTMX dá UX reativa sem JS custom |
| CSS | Tailwind (via CDN) | Utilitário, dark mode nativo, sem build step |
| Auth | Supabase Auth | Grátis até 50k MAU; login e-mail + Google OAuth; dá user_id pro tenant |
| Banco | Supabase PostgreSQL | Grátis até 500MB; já vem com o auth; managed |
| ORM | SQLAlchemy 2.0 + Alembic | Migrations versionadas; async support |
| ML engine | scikit-learn + SHAP | Reaproveitado do template; GradientBoosting + TreeExplainer |
| Tradução XAI | Google Gemini Pro | Transforma output numérico do SHAP em frase legível em pt-BR |
| Cobrança | Mercado Pago (Checkout Pro) | BR-first; Pix + cartão; sem mensalidade, só % por transação |
| Analytics | PostHog (plano grátis) | Product analytics; como o USUÁRIO usa o SaaS, não análise dos leads |
| Deploy | Render.com (free tier) ou Hostinger VPS | Inicialmente free tier pra validar |
| CI | GitHub Actions | Roda pytest no push |

## Estrutura de pastas

```
leadlens-saas/
├── CLAUDE.md              ← você está aqui
├── pyproject.toml         ← dependências e config
├── .env.example           ← variáveis de ambiente (nunca commitar o .env real)
│
├── app/                   ← aplicação FastAPI principal
│   ├── main.py            ← instância FastAPI, lifespan, middlewares
│   ├── config.py          ← settings via pydantic-settings (lê .env)
│   ├── database.py        ← engine SQLAlchemy async + session factory
│   ├── models.py          ← ORM models (tenants, datasets, models, scores)
│   ├── dependencies.py    ← get_db, get_current_tenant (auth middleware)
│   │
│   ├── routers/
│   │   ├── auth.py        ← login, cadastro, callback Google OAuth
│   │   ├── datasets.py    ← upload CSV, mapeamento de colunas
│   │   ├── scoring.py     ← treinar modelo, pontuar leads, explicar
│   │   └── dashboard.py   ← página principal com os cards e tabela
│   │
│   ├── templates/         ← Jinja2 HTML templates
│   │   ├── base.html      ← layout base (nav, HTMX, Tailwind CDN)
│   │   ├── login.html
│   │   ├── upload.html
│   │   ├── mapping.html
│   │   └── dashboard.html
│   │
│   └── static/
│       └── css/
│           └── custom.css ← overrides mínimos que Tailwind não cobre
│
├── engine/                ← motor de scoring (REAPROVEITADO do template)
│   ├── config.py          ← feature schema dinâmico (vem do mapping do tenant)
│   ├── pipeline.py        ← ColumnTransformer + GradientBoosting + imputers
│   ├── explainability.py  ← SHAP TreeExplainer → reason list
│   └── trainer.py         ← treina, salva artefato, retorna métricas
│
├── migrations/            ← Alembic migrations
│   └── ...
│
└── tests/
    ├── test_auth.py
    ├── test_upload.py
    ├── test_scoring.py
    └── conftest.py        ← fixtures: fake tenant, fake CSV, test client
```

## Banco de dados — schema multi-tenant

Todas as tabelas têm `tenant_id`. Toda query filtra por ele. NUNCA fazer query
sem WHERE tenant_id = X (exceto em tabelas de sistema).

```sql
-- tenants: cada cliente do SaaS
CREATE TABLE tenants (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name        VARCHAR NOT NULL,
    email       VARCHAR UNIQUE NOT NULL,
    plan        VARCHAR DEFAULT 'free',
    supabase_id VARCHAR UNIQUE NOT NULL,  -- vem do Supabase Auth
    created_at  TIMESTAMPTZ DEFAULT now()
);

-- datasets: cada CSV enviado
CREATE TABLE datasets (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       UUID REFERENCES tenants(id) ON DELETE CASCADE,
    filename        VARCHAR NOT NULL,
    column_mapping  JSONB NOT NULL,        -- {"col_original": "campo_modelo"}
    target_column   VARCHAR NOT NULL,      -- qual coluna = converteu sim/não
    row_count       INT,
    uploaded_at     TIMESTAMPTZ DEFAULT now()
);

-- models: cada modelo treinado
CREATE TABLE models (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       UUID REFERENCES tenants(id) ON DELETE CASCADE,
    dataset_id      UUID REFERENCES datasets(id) ON DELETE CASCADE,
    artifact_path   VARCHAR NOT NULL,      -- caminho do .joblib
    metrics         JSONB,                 -- {"roc_auc": 0.74, "pr_auc": 0.63}
    is_active       BOOLEAN DEFAULT true,  -- só 1 ativo por tenant
    trained_at      TIMESTAMPTZ DEFAULT now()
);

-- scores: cada lead pontuado
CREATE TABLE scores (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id   UUID REFERENCES tenants(id) ON DELETE CASCADE,
    model_id    UUID REFERENCES models(id) ON DELETE CASCADE,
    lead_data   JSONB NOT NULL,            -- dados originais do lead
    score       FLOAT NOT NULL,
    label       VARCHAR NOT NULL,          -- hot / warm / cold
    top_drivers JSONB NOT NULL,            -- output do SHAP
    scored_at   TIMESTAMPTZ DEFAULT now()
);
```

## Regras de desenvolvimento

1. **Português BR** em toda interface (botões, labels, mensagens de erro, placeholders).
2. **Dark mode only** — não implementar light mode.
3. **Mobile responsive** mas desktop-first — o usuário principal tá no computador.
4. **Nunca confiar em input do usuário** — validar CSV (tamanho, formato, encoding),
   sanitizar nomes de coluna, limitar rows por plano.
5. **Tenant isolation é sagrado** — code review mental em toda query: "tem WHERE tenant_id?"
6. **Erros amigáveis** — o usuário não é dev. "Algo deu errado" é melhor que traceback.
7. **Testes primeiro para auth e scoring** — as duas partes onde bug = desastre.

## Design tokens (consistente com a landing page já publicada)

```css
--ink: #0A0C11;
--surface: #14171F;
--surface-2: #1A1E29;
--line: #252B3A;
--text: #ECEEF4;
--muted: #878E9F;
--hot: #FF5C38;
--cold: #5E8BFF;
--gold: #FFC24B;
--success: #34D399;
```

Fontes: Bricolage Grotesque (headings), Hanken Grotesk (body), JetBrains Mono (dados/scores).

## Fluxo do usuário (happy path)

1. Abre o site → tela de login
2. Cadastra ou entra com Google → Supabase Auth cria sessão
3. Primeira vez: tela de upload (drop zone) → sobe CSV
4. Tela de mapeamento: vê suas colunas, mapeia pra campos do modelo, indica coluna target
5. Clica "Treinar modelo" → engine treina, salva artefato, redireciona pro dashboard
6. Dashboard: vê cards de resumo, tabela rankeada, clica num lead e vê o "Por que esse score?"
7. Pode re-subir CSV novo, retreinar, exportar scores como CSV

## Como rodar localmente

```bash
cp .env.example .env          # preenche as keys do Supabase e Gemini
pip install -e ".[dev]"       # instala tudo incluindo pytest
alembic upgrade head          # cria as tabelas no Supabase
uvicorn app.main:app --reload # sobe em localhost:8000
```

## Variáveis de ambiente necessárias

```
SUPABASE_URL=https://xxx.supabase.co
SUPABASE_ANON_KEY=eyJ...
SUPABASE_SERVICE_KEY=eyJ...
GEMINI_API_KEY=AIza...
DATABASE_URL=postgresql+asyncpg://user:pass@host:5432/postgres
SECRET_KEY=um-segredo-longo-qualquer
```
