import os, glob, warnings, time
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OrdinalEncoder, OneHotEncoder, StandardScaler,
    FunctionTransformer, SplineTransformer, TargetEncoder,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier

warnings.filterwarnings('ignore')
SEED = 42
print('scikit-learn:', sklearn.__version__)

# ==============================================================================
# 1. CARREGAMENTO DOS DADOS
# ==============================================================================
def achar(nome):
    for raiz in ['.', '/content', '/kaggle/input', '/mnt/user-data/uploads']:
        for caminho in glob.glob(os.path.join(raiz, '**', nome), recursive=True):
            return caminho
    raise FileNotFoundError(f"Arquivo não encontrado: {nome}")

treino = pd.read_csv(achar('conjunto_de_treinamento.csv'))
teste  = pd.read_csv(achar('conjunto_de_teste.csv'))
exemplo = pd.read_csv(achar('exemplo_arquivo_respostas.csv'))
print(f'Treino: {treino.shape} | Teste: {teste.shape} | Exemplo: {exemplo.shape}')

# ==============================================================================
# 2. LIMPEZA E ENGENHARIA DE ATRIBUTOS (CONJUNTO ENXUTO DA V6)
# ==============================================================================
DESCARTAR = [
    'id_solicitante', 'grau_instrucao', 'possui_telefone_celular',
    'qtde_contas_bancarias_especiais', 'local_onde_trabalha'
]

CAT = [
    'produto_solicitado', 'forma_envio_solicitacao', 'sexo', 'estado_civil', 'nacionalidade',
    'estado_onde_nasceu', 'estado_onde_reside', 'possui_telefone_residencial',
    'codigo_area_telefone_residencial', 'tipo_residencia', 'vinculo_formal_com_empresa',
    'estado_onde_trabalha', 'possui_telefone_trabalho', 'codigo_area_telefone_trabalho',
    'profissao', 'ocupacao', 'profissao_companheiro'
]

def limpar(d):
    d = d.copy()
    for c in d.select_dtypes(exclude='number'):
        d[c] = d[c].astype(str).str.strip().replace({'': np.nan, 'nan': np.nan, 'NULL': np.nan, 'XX': np.nan})
    d['sexo'] = d['sexo'].fillna('N')
    for c in CAT:
        d[c] = d[c].apply(
            lambda v: 'NA' if pd.isna(v) else (
                str(int(v)) if isinstance(v, (int, float, np.integer, np.floating)) else str(v)
            )
        )
    return d.drop(columns=DESCARTAR)

def criar_atributos(d):
    d = d.copy()
    cep = d['local_onde_reside'].fillna(0).astype(int)
    d['cep1'] = (cep // 100).astype(str)
    d['cep2'] = (cep // 10).astype(str)

    d['res_eq_nasc'] = (d['estado_onde_nasceu'] == d['estado_onde_reside']).astype(int)
    d['res_eq_trab'] = (d['estado_onde_reside'] == d['estado_onde_trabalha']).astype(int)
    d['area_res_eq_trab'] = (d['codigo_area_telefone_residencial'] == d['codigo_area_telefone_trabalho']).astype(int)
    d['trab_na'] = (d['estado_onde_trabalha'] == 'NA').astype(int)

    d['renda_total'] = d['renda_mensal_regular'] + d['renda_extra']
    d['renda_pp'] = d['renda_total'] / (d['qtde_dependentes'] + 1)

    d['idade_menor18'] = (d['idade'] < 18).astype(int)
    d['idade_maior70'] = (d['idade'] > 70).astype(int)
    d['meses_res_por_idade'] = d['meses_na_residencia'] / (d['idade'] + 1)
    d['idade_x_venc'] = d['idade'] * d['dia_vencimento']

    d['n_ausentes'] = d.isin(['NA']).sum(axis=1) + d[['meses_na_residencia', 'grau_instrucao_companheiro']].isna().sum(axis=1)
    d['n_cartoes'] = d[[
        'possui_cartao_visa', 'possui_cartao_mastercard', 'possui_cartao_diners',
        'possui_cartao_amex', 'possui_outros_cartoes'
    ]].sum(axis=1)
    return d

y = treino['inadimplente'].values
X = criar_atributos(limpar(treino.drop(columns='inadimplente')))
T = criar_atributos(limpar(teste))

CAT_NOVAS = ['cep1', 'cep2']
NUM = [c for c in X.columns if c not in CAT and c not in CAT_NOVAS]
CAT_TODAS = CAT + CAT_NOVAS

ALTA = [
    'codigo_area_telefone_residencial', 'codigo_area_telefone_trabalho',
    'estado_onde_nasceu', 'estado_onde_reside', 'estado_onde_trabalha',
    'profissao', 'profissao_companheiro', 'cep2'
]
BAIXA = [c for c in CAT_TODAS if c not in ALTA]

# Frequência não supervisionada (treino + teste, sem usar o alvo)
FREQ = [
    'codigo_area_telefone_residencial', 'codigo_area_telefone_trabalho',
    'local_onde_reside', 'cep2', 'estado_onde_reside', 'estado_onde_nasceu',
    'profissao', 'idade', 'renda_mensal_regular', 'meses_na_residencia'
]
TODOS = pd.concat([X, T[X.columns]], ignore_index=True)
for c in FREQ:
    cont = TODOS[c].value_counts()
    X['f_' + c] = np.log1p(X[c].map(cont).values)
    T['f_' + c] = np.log1p(T[c].map(cont).values)

NUM_GB = NUM + ['f_' + c for c in FREQ]
print(f'Atributos -> LogReg: {len(NUM)} num + {len(CAT_TODAS)} cat | GB: {len(NUM_GB)} num + {len(BAIXA)} baixa + {len(ALTA)} alta(TE)')

# ==============================================================================
# 3. MODELOS (V6 COM REGULARIZAÇÃO REFORÇADA PARA SEGURAR O GAP)
# ==============================================================================
def ordinal():
    return OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1, encoded_missing_value=-1)

def target_enc(smooth=30, seed=0):
    return TargetEncoder(target_type='binary', smooth=smooth, cv=5, random_state=seed)

def montar_hgb(num, cat, te=(), te_smooth=30, seed=SEED, **params):
    blocos = [('n', 'passthrough', num), ('c', ordinal(), cat)]
    mascara = [False] * len(num) + [True] * len(cat)
    if te:
        blocos.append(('t', target_enc(smooth=te_smooth, seed=seed), list(te)))
        mascara += [False] * len(te)
    p = dict(
        random_state=seed,
        learning_rate=0.03,
        max_iter=250,
        max_leaf_nodes=15,
        l2_regularization=10,
        min_samples_leaf=100,
        max_features=0.5
    )
    p.update(params)
    return Pipeline([
        ('pre', ColumnTransformer(blocos)),
        ('m', HistGradientBoostingClassifier(categorical_features=mascara, **p))
    ])

def montar_logreg(C=0.03):
    dinheiro = ['renda_mensal_regular', 'renda_extra', 'valor_patrimonio_pessoal', 'renda_total', 'renda_pp']
    resto = [c for c in NUM if c not in dinheiro + ['idade']]
    num = Pipeline([
        ('imp', SimpleImputer(strategy='median')),
        ('log', FunctionTransformer(lambda d: np.log1p(np.clip(d, 0, None)))),
        ('esc', StandardScaler())
    ])
    idade = Pipeline([
        ('imp', SimpleImputer(strategy='median')),
        ('sp', SplineTransformer(n_knots=8, degree=3, knots='quantile'))
    ])
    pre = ColumnTransformer([
        ('n', num, dinheiro + resto),
        ('i', idade, ['idade']),
        ('c', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=30), CAT_TODAS)
    ])
    return Pipeline([('pre', pre), ('m', LogisticRegression(C=C, max_iter=5000))])

# Mesmas 3 configs da V6, porém com leve reforço de regularização (L2 e leaf)
CFG_A = dict(min_samples_leaf=220, l2_regularization=35, max_features=0.45, max_iter=290, max_leaf_nodes=14, learning_rate=0.03)
CFG_B = dict(min_samples_leaf=140, l2_regularization=20, max_features=0.45, max_iter=270, max_leaf_nodes=14, learning_rate=0.03)
CFG_C = dict(min_samples_leaf=200, l2_regularization=30, max_features=0.40, max_iter=330, max_leaf_nodes=11, learning_rate=0.025)

def montar_ensemble(sementes=(0, 1, 2), peso_lr=0.50, C_lr=0.03):
    ests = []
    for s in sementes:
        ests.append((f'gbA_{s}', montar_hgb(NUM_GB, BAIXA, te=ALTA, te_smooth=25, seed=s, **CFG_A)))
        ests.append((f'gbB_{s}', montar_hgb(NUM_GB, BAIXA, te=ALTA, te_smooth=35, seed=s + 100, **CFG_B)))
        ests.append((f'gbC_{s}', montar_hgb(NUM_GB, BAIXA, te=ALTA, te_smooth=30, seed=s + 200, **CFG_C)))
    n_gb = len(ests)
    ests.append(('lr', montar_logreg(C=C_lr)))

    peso_gb_total = 1.0 - peso_lr
    pesos = [peso_gb_total / n_gb] * n_gb + [peso_lr]
    return VotingClassifier(ests, voting='soft', weights=pesos)

# ==============================================================================
# 4. VALIDAÇÃO CRUZADA INDEPENDENTE (MESMOS FOLDS DA V6)
# ==============================================================================
cv_final = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=2026)

def avaliar(nome, modelo, dados):
    t = time.time()
    s = cross_val_score(modelo, dados, y, cv=cv_final, scoring='accuracy', n_jobs=-1)
    print(f'{nome:68s} {s.mean():.4f} ± {s.std():.4f}  ({time.time()-t:.0f}s)')
    return s.mean()

print('\n--- Comparação nos folds independentes (random_state=2026) ---')
s_c025 = avaliar('ENSEMBLE (50% GB / 50% LR, C=0.025)', montar_ensemble(sementes=(0, 1, 2), peso_lr=0.50, C_lr=0.025), X)
s_c030 = avaliar('ENSEMBLE (50% GB / 50% LR, C=0.030)', montar_ensemble(sementes=(0, 1, 2), peso_lr=0.50, C_lr=0.030), X)

melhor_C = 0.030 if s_c030 >= s_c025 else 0.025
score_final = max(s_c030, s_c025)
print(f'\nConfiguração escolhida -> peso_lr=0.50 | C={melhor_C:.3f} (CV: {score_final:.4f})')

# ==============================================================================
# 5. TREINO FINAL (15 SEMENTES x 3 CONFIGS = 45 GBs + LOGREG) E SUBMISSÃO
# ==============================================================================
print('\nTreinando ensemble final com 100% dos dados (45 GBs + LogReg)...')
t0 = time.time()
final = montar_ensemble(sementes=tuple(range(15)), peso_lr=0.50, C_lr=melhor_C).fit(X, y)
print(f'Treino final concluído em {time.time() - t0:.1f}s')

acc_treino = (final.predict(X) == y).mean()
print(f'Acurácia no treino: {acc_treino:.4f} | Gap (Treino - CV): {acc_treino - score_final:.4f}')

pred = final.predict(T[X.columns])
submissao = pd.DataFrame({
    'id_solicitante': teste['id_solicitante'],
    'inadimplente': pred.astype(int)
})

assert list(submissao.columns) == list(exemplo.columns), "Colunas incorretas!"
assert len(submissao) == len(exemplo) == 5000, "Número de linhas incorreto!"
assert (submissao['id_solicitante'].values == exemplo['id_solicitante'].values).all(), "IDs fora de ordem!"

submissao.to_csv('submission.csv', index=False)
print('Arquivo submission.csv salvo com sucesso:', submissao.shape)
print('Proporção prevista no teste:', submissao['inadimplente'].value_counts(normalize=True).round(3).to_dict())
