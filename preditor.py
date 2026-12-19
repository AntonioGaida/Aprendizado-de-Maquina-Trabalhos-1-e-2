import os, glob, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from scipy.optimize import minimize
import lightgbm as lgb
from catboost import CatBoostRegressor

warnings.filterwarnings('ignore')

# 1. CARGA DOS DADOS
def find(name):
    hits = glob.glob(f'/kaggle/input/**/{name}', recursive=True) + glob.glob(name)
    assert hits, f'Arquivo {name} não encontrado'
    return hits[0]

tr = pd.read_csv(find('conjunto_de_treinamento.csv'))
te = pd.read_csv(find('conjunto_de_teste.csv'))
print(f"Treino: {tr.shape} | Teste: {te.shape}")

FLAGS = ['churrasqueira','estacionamento','piscina','playground','quadra',
         's_festas','s_jogos','s_ginastica','sauna','vista_mar']

# 2. CORREÇÃO DE ERROS DE DIGITAÇÃO NA ÁREA ÚTIL (10x) SEM USAR O PREÇO
def area_flags(tr, te, thr=5.0):
    al = pd.concat([tr.drop(columns=['preco']), te], ignore_index=True)
    F = pd.DataFrame({
        'q': al.quartos,
        's': al.suites,
        'v': al.vagas.clip(upper=8),
        'casa': (al.tipo == 'Casa').astype(int),
        'b': pd.Categorical(al.bairro),
        'n': al[FLAGS].sum(axis=1)
    })
    la = np.log(al.area_util.values)
    hat = np.zeros(len(al))
    for a, b in KFold(5, shuffle=True, random_state=42).split(F):
        m = lgb.LGBMRegressor(objective='l1', n_estimators=300, learning_rate=0.05,
                              num_leaves=8, min_child_samples=25, verbose=-1, n_jobs=-1)
        m.fit(F.iloc[a], la[a])
        hat[b] = m.predict(F.iloc[b])
    ratio = np.exp(la - hat)
    sus = ((ratio > thr) & (al.area_util.values >= 300)).astype(int)
    return sus[:len(tr)], sus[len(tr):]

tr['area_sus'], te['area_sus'] = area_flags(tr, te)
tr['area_util'] = np.where(tr.area_sus == 1, (tr.area_util / 10).round(1), tr.area_util).astype(float)
te['area_util'] = np.where(te.area_sus == 1, (te.area_util / 10).round(1), te.area_util).astype(float)

tr['ppm'] = tr.preco / tr.area_util
bad = ((tr.ppm < 1000) | (tr.ppm > 25000) | (tr.preco < 50000)).values
ok = ~bad
print(f"Áreas corrigidas -> Treino: {tr.area_sus.sum()} | Teste: {te.area_sus.sum()}")
print(f"Outliers extremos removidos do treino: {bad.sum()}")

# 3. ENGENHARIA DE ATRIBUTOS + TF-IDF / SVD EM 'diferenciais'
ATOMS = ['piscina','churrasqueira','playground','salao de festas','sauna','copa',
         'estacionamento visitantes','frente para o mar','campo de futebol','esquina',
         'quadra poliesportiva','sala de ginastica','salao de jogos','children care',
         'hidromassagem','vestiario']

def feats(d):
    X = pd.DataFrame(index=d.index)
    for c in ['quartos','suites','vagas','area_util','area_extra'] + FLAGS:
        X[c] = d[c].astype(float)
    X['log_area']   = np.log(d.area_util)
    X['log_extra']  = np.log1p(d.area_extra)
    X['area_total'] = d.area_util + d.area_extra
    X['log_area_total'] = np.log1p(X['area_total'])
    X['ratio_extra_util'] = d.area_extra / d.area_util.clip(lower=1)
    q = d.quartos.clip(lower=1)
    X['area_por_quarto'] = d.area_util / q
    X['suites_ratio']    = d.suites / q
    X['vaga_por_quarto'] = d.vagas / q
    X['suites_x_vagas']  = d.suites * d.vagas
    X['area_x_vagas']    = d.area_util * d.vagas
    X['n_lazer'] = d[FLAGS].sum(axis=1)
    X['lazer_por_m2'] = X['n_lazer'] / d.area_util.clip(lower=1)
    for a in ATOMS:
        X['d_' + a.replace(' ', '_')] = d.diferenciais.fillna('').str.contains(a, regex=False).astype(float)
    X['dif_len'] = d.diferenciais.fillna('').str.len().astype(float)
    X['dif_cnt'] = d.diferenciais.fillna('').str.count(',').astype(float) + (d.diferenciais.fillna('') != '').astype(float)
    X['casa'] = (d.tipo == 'Casa').astype(float)
    X['pf']   = (d.tipo_vendedor == 'Pessoa Fisica').astype(float)
    X['area_sus'] = d.area_sus.astype(float)
    return X

Xtr_base, Xte_base = feats(tr), feats(te)

all_dif = pd.concat([tr['diferenciais'], te['diferenciais']], ignore_index=True).fillna('').astype(str)
tfidf = TfidfVectorizer(max_features=300, ngram_range=(1, 2), min_df=5)
dif_mat = tfidf.fit_transform(all_dif)
svd = TruncatedSVD(n_components=12, random_state=42)
dif_svd = svd.fit_transform(dif_mat)
for i in range(dif_svd.shape[1]):
    Xtr_base[f'dif_svd_{i}'] = dif_svd[:len(tr), i]
    Xte_base[f'dif_svd_{i}'] = dif_svd[len(tr):, i]

al_bairro = pd.concat([tr[['bairro','area_util','quartos','vagas']], te[['bairro','area_util','quartos','vagas']]], ignore_index=True)
b_freq = al_bairro['bairro'].value_counts()
b_area_med = al_bairro.groupby('bairro')['area_util'].median()
b_q_med = al_bairro.groupby('bairro')['quartos'].median()
b_v_med = al_bairro.groupby('bairro')['vagas'].median()

for df_src, df_dst in [(tr, Xtr_base), (te, Xte_base)]:
    df_dst['bairro_freq'] = df_src['bairro'].map(b_freq).astype(float)
    df_dst['area_rel_bairro'] = df_src['area_util'] / df_src['bairro'].map(b_area_med).clip(lower=1)
    df_dst['quartos_rel_bairro'] = df_src['quartos'] - df_src['bairro'].map(b_q_med)
    df_dst['vagas_rel_bairro'] = df_src['vagas'] - df_src['bairro'].map(b_v_med)

b_tr_arr = tr['bairro'].astype(str).values
b_te_arr = te['bairro'].astype(str).values
bt_tr = (tr['bairro'].astype(str) + "_" + tr['tipo'].astype(str)).values
bt_te = (te['bairro'].astype(str) + "_" + te['tipo'].astype(str)).values
bq_tr = (tr['bairro'].astype(str) + "_" + tr['quartos'].clip(upper=5).astype(str)).values
bq_te = (te['bairro'].astype(str) + "_" + te['quartos'].clip(upper=5).astype(str)).values

cats = pd.concat([tr.bairro, te.bairro]).astype('category').cat.categories
X_lgb, X_lgb_te = Xtr_base.copy(), Xte_base.copy()
X_lgb['bairro'] = pd.Categorical(tr.bairro, categories=cats)
X_lgb_te['bairro'] = pd.Categorical(te.bairro, categories=cats)

X_cat, X_cat_te = Xtr_base.copy(), Xte_base.copy()
X_cat['bairro'] = b_tr_arr
X_cat_te['bairro'] = b_te_arr

dum = pd.get_dummies(pd.concat([tr.bairro, te.bairro]).astype(str)).astype(float)
X_tree = pd.concat([Xtr_base, dum.iloc[:len(tr)].set_index(Xtr_base.index)], axis=1)
X_tree_te = pd.concat([Xte_base, dum.iloc[len(tr):].set_index(Xte_base.index)], axis=1)

y_raw = tr.preco.values
is_casa_tr = (tr.tipo == 'Casa').values
is_casa_te = (te.tipo == 'Casa').values

# 4. FUNÇÕES AUXILIARES (NESTED 5-FOLD OOF TARGET ENCODING)
def rmspe(yt, yp):
    return float(np.sqrt(np.mean(((yt - yp) / yt) ** 2)))

def make_weights_raw(v):
    w = 1.0 / (v / 1e5) ** 2
    return w / w.mean()

def make_weights_ppm(v, a):
    w = (a / v) ** 2
    return w / w.mean()

def compute_te_maps(b_arr, bt_arr, bq_arr, ppm_arr):
    global_med = np.median(ppm_arr)
    sb = pd.DataFrame({'k': b_arr, 'ppm': ppm_arr}).groupby('k')['ppm'].agg(['count', 'median'])
    enc_b = (sb['count'] * sb['median'] + 5.0 * global_med) / (sb['count'] + 5.0)
    sbt = pd.DataFrame({'k': bt_arr, 'ppm': ppm_arr}).groupby('k')['ppm'].agg(['count', 'median'])
    enc_bt = (sbt['count'] * sbt['median'] + 8.0 * global_med) / (sbt['count'] + 8.0)
    sbq = pd.DataFrame({'k': bq_arr, 'ppm': ppm_arr}).groupby('k')['ppm'].agg(['count', 'median'])
    enc_bq = (sbq['count'] * sbq['median'] + 8.0 * global_med) / (sbq['count'] + 8.0)
    return global_med, enc_b, enc_bt, enc_bq

def add_nested_oof_te(X_tr_f, y_tr_f, b_tr_f, bt_tr_f, bq_tr_f,
                      X_va_f, b_va_f, bt_va_f, bq_va_f,
                      X_te_f, b_te_f, bt_te_f, bq_te_f,
                      a_tr, a_va, a_te):
    ppm_tr = y_tr_f / a_tr
    Xtr_o, Xva_o, Xte_o = X_tr_f.copy(), X_va_f.copy(), X_te_f.copy()

    b_enc_tr  = np.zeros(len(X_tr_f))
    bt_enc_tr = np.zeros(len(X_tr_f))
    bq_enc_tr = np.zeros(len(X_tr_f))
    inner_kf = KFold(5, shuffle=True, random_state=7)
    for itr, iva in inner_kf.split(X_tr_f):
        g_m, eb, ebt, ebq = compute_te_maps(b_tr_f[itr], bt_tr_f[itr], bq_tr_f[itr], ppm_tr[itr])
        b_s  = pd.Series(b_tr_f[iva]).map(eb).fillna(g_m)
        bt_s = pd.Series(bt_tr_f[iva]).map(ebt).fillna(b_s)
        bq_s = pd.Series(bq_tr_f[iva]).map(ebq).fillna(b_s)
        b_enc_tr[iva]  = b_s.values
        bt_enc_tr[iva] = bt_s.values
        bq_enc_tr[iva] = bq_s.values

    g_m, eb_f, ebt_f, ebq_f = compute_te_maps(b_tr_f, bt_tr_f, bq_tr_f, ppm_tr)

    for df_o, b_arr, bt_arr, bq_arr, area_arr, precomp in [
        (Xtr_o, b_tr_f, bt_tr_f, bq_tr_f, a_tr, (b_enc_tr, bt_enc_tr, bq_enc_tr)),
        (Xva_o, b_va_f, bt_va_f, bq_va_f, a_va, None),
        (Xte_o, b_te_f, bt_te_f, bq_te_f, a_te, None)
    ]:
        if precomp is not None:
            df_o['b_ppm_enc'], df_o['bt_ppm_enc'], df_o['bq_ppm_enc'] = precomp
        else:
            b_s = pd.Series(b_arr).map(eb_f).fillna(g_m)
            df_o['b_ppm_enc']  = b_s.values
            df_o['bt_ppm_enc'] = pd.Series(bt_arr).map(ebt_f).fillna(b_s).values
            df_o['bq_ppm_enc'] = pd.Series(bq_arr).map(ebq_f).fillna(b_s).values
        df_o['est_preco_b']  = df_o['b_ppm_enc'] * area_arr
        df_o['est_preco_bt'] = df_o['bt_ppm_enc'] * area_arr
        df_o['est_preco_bq'] = df_o['bq_ppm_enc'] * area_arr

    return Xtr_o, Xva_o, Xte_o

# 5. TREINO V5: FOCO EM HUBER + BAGGING (EXTRATREES + RANDOM FOREST)
P_LGB_RAW = dict(
    n_estimators=950, learning_rate=0.014, num_leaves=28, min_child_samples=15,
    subsample=0.85, colsample_bytree=0.65, reg_lambda=0.05, reg_alpha=0.01,
    min_split_gain=0.05, max_bin=255, cat_smooth=2.0, min_data_per_group=20,
    subsample_freq=1, verbose=-1, n_jobs=-1
)

P_LGB_HUBER = dict(
    objective='huber', alpha=1.2,
    n_estimators=1100, learning_rate=0.014, num_leaves=24, min_child_samples=18,
    subsample=0.85, colsample_bytree=0.60, reg_lambda=0.1, reg_alpha=0.02,
    min_split_gain=0.05, max_bin=255, cat_smooth=2.5, min_data_per_group=20,
    subsample_freq=1, verbose=-1, n_jobs=-1
)

P_LGB_HUBER_PPM = dict(
    objective='huber', alpha=1.2,
    n_estimators=1100, learning_rate=0.014, num_leaves=26, min_child_samples=16,
    subsample=0.85, colsample_bytree=0.60, reg_lambda=0.1, reg_alpha=0.02,
    min_split_gain=0.04, max_bin=255, cat_smooth=3.0, min_data_per_group=20,
    subsample_freq=1, verbose=-1, n_jobs=-1
)

P_LGB_PPM = dict(
    n_estimators=950, learning_rate=0.014, num_leaves=30, min_child_samples=15,
    subsample=0.85, colsample_bytree=0.60, reg_lambda=0.1, reg_alpha=0.01,
    min_split_gain=0.03, max_bin=255, cat_smooth=3.0, min_data_per_group=20,
    subsample_freq=1, verbose=-1, n_jobs=-1
)

NAMES = ['LGB-rmspe', 'LGB-huber', 'LGB-huber-ppm', 'LGB-ppm', 'CAT-rmspe', 'CAT-huber', 'ET-ppm', 'RF-ppm']
SEEDS = [0, 42, 123, 777, 2026]
N_FOLDS = 10
kf = KFold(N_FOLDS, shuffle=True, random_state=42)

oof = {n: np.zeros(len(tr)) for n in NAMES}
preds_te = {n: np.zeros(len(te)) for n in NAMES}

print(f"\nTreinando {len(NAMES)} modelos x {N_FOLDS} folds...")

for fold, (tr_idx, va_idx) in enumerate(kf.split(Xtr_base)):
    tr_idx_ok = tr_idx[ok[tr_idx]]
    ya = y_raw[tr_idx_ok]
    a_tr = tr['area_util'].values[tr_idx_ok]
    a_va = tr['area_util'].values[va_idx]
    a_te = te['area_util'].values

    w_raw = make_weights_raw(ya)
    w_ppm = make_weights_ppm(ya, a_tr)
    y_ppm = ya / a_tr

    Xtr_l, Xva_l, Xte_l = add_nested_oof_te(
        X_lgb.iloc[tr_idx_ok], ya, b_tr_arr[tr_idx_ok], bt_tr[tr_idx_ok], bq_tr[tr_idx_ok],
        X_lgb.iloc[va_idx], b_tr_arr[va_idx], bt_tr[va_idx], bq_tr[va_idx],
        X_lgb_te, b_te_arr, bt_te, bq_te, a_tr, a_va, a_te
    )
    Xtr_c, Xva_c, Xte_c = add_nested_oof_te(
        X_cat.iloc[tr_idx_ok], ya, b_tr_arr[tr_idx_ok], bt_tr[tr_idx_ok], bq_tr[tr_idx_ok],
        X_cat.iloc[va_idx], b_tr_arr[va_idx], bt_tr[va_idx], bq_tr[va_idx],
        X_cat_te, b_te_arr, bt_te, bq_te, a_tr, a_va, a_te
    )
    Xtr_t, Xva_t, Xte_t = add_nested_oof_te(
        X_tree.iloc[tr_idx_ok], ya, b_tr_arr[tr_idx_ok], bt_tr[tr_idx_ok], bq_tr[tr_idx_ok],
        X_tree.iloc[va_idx], b_tr_arr[va_idx], bt_tr[va_idx], bq_tr[va_idx],
        X_tree_te, b_te_arr, bt_te, bq_te, a_tr, a_va, a_te
    )

    for seed in SEEDS:
        # LightGBM
        m1 = lgb.LGBMRegressor(**P_LGB_RAW, random_state=seed)
        m1.fit(Xtr_l, ya / 1e5, sample_weight=w_raw)
        oof['LGB-rmspe'][va_idx] += (m1.predict(Xva_l) * 1e5) / len(SEEDS)
        preds_te['LGB-rmspe'] += (m1.predict(Xte_l) * 1e5) / (N_FOLDS * len(SEEDS))

        m2 = lgb.LGBMRegressor(**P_LGB_HUBER, random_state=seed)
        m2.fit(Xtr_l, ya / 1e5, sample_weight=w_raw)
        oof['LGB-huber'][va_idx] += (m2.predict(Xva_l) * 1e5) / len(SEEDS)
        preds_te['LGB-huber'] += (m2.predict(Xte_l) * 1e5) / (N_FOLDS * len(SEEDS))

        m3 = lgb.LGBMRegressor(**P_LGB_HUBER_PPM, random_state=seed)
        m3.fit(Xtr_l, y_ppm / 1e3, sample_weight=w_ppm)
        oof['LGB-huber-ppm'][va_idx] += (m3.predict(Xva_l) * 1e3 * a_va) / len(SEEDS)
        preds_te['LGB-huber-ppm'] += (m3.predict(Xte_l) * 1e3 * a_te) / (N_FOLDS * len(SEEDS))

        m4 = lgb.LGBMRegressor(**P_LGB_PPM, random_state=seed)
        m4.fit(Xtr_l, y_ppm / 1e3, sample_weight=w_ppm)
        oof['LGB-ppm'][va_idx] += (m4.predict(Xva_l) * 1e3 * a_va) / len(SEEDS)
        preds_te['LGB-ppm'] += (m4.predict(Xte_l) * 1e3 * a_te) / (N_FOLDS * len(SEEDS))

        # CatBoost (rmspe + huber)
        m5 = CatBoostRegressor(iterations=1900, learning_rate=0.032, depth=7, l2_leaf_reg=3.5,
                               cat_features=['bairro'], verbose=0, thread_count=-1, random_seed=seed)
        m5.fit(Xtr_c, ya / 1e5, sample_weight=w_raw)
        oof['CAT-rmspe'][va_idx] += (m5.predict(Xva_c) * 1e5) / len(SEEDS)
        preds_te['CAT-rmspe'] += (m5.predict(Xte_c) * 1e5) / (N_FOLDS * len(SEEDS))

        m6 = CatBoostRegressor(loss_function='Huber:delta=1.2', iterations=1900, learning_rate=0.032, depth=7, l2_leaf_reg=3.5,
                               cat_features=['bairro'], verbose=0, thread_count=-1, random_seed=seed)
        m6.fit(Xtr_c, ya / 1e5, sample_weight=w_raw)
        oof['CAT-huber'][va_idx] += (m6.predict(Xva_c) * 1e5) / len(SEEDS)
        preds_te['CAT-huber'] += (m6.predict(Xte_c) * 1e5) / (N_FOLDS * len(SEEDS))

    # ExtraTrees + RandomForest (2 seeds por fold para Bagging ainda mais estável)
    for b_seed in [42, 2026]:
        et = ExtraTreesRegressor(n_estimators=400, max_depth=20, min_samples_leaf=2, max_features=0.6,
                                 n_jobs=-1, random_state=b_seed + fold)
        et.fit(Xtr_t, y_ppm / 1e3, sample_weight=w_ppm)
        oof['ET-ppm'][va_idx] += (et.predict(Xva_t) * 1e3 * a_va) / 2.0
        preds_te['ET-ppm'] += (et.predict(Xte_t) * 1e3 * a_te) / (N_FOLDS * 2.0)

        rf = RandomForestRegressor(n_estimators=300, max_depth=18, min_samples_leaf=3, max_features=0.5,
                                   n_jobs=-1, random_state=b_seed + fold)
        rf.fit(Xtr_t, y_ppm / 1e3, sample_weight=w_ppm)
        oof['RF-ppm'][va_idx] += (rf.predict(Xva_t) * 1e3 * a_va) / 2.0
        preds_te['RF-ppm'] += (rf.predict(Xte_t) * 1e3 * a_te) / (N_FOLDS * 2.0)

    print(f"Fold {fold+1}/{N_FOLDS} concluído.")

# 6. ENSEMBLE SLSQP + FATOR DE ESCALA POR TIPO (COM PISO DE CASA LIBERADO)
print("\n--- RMSPE (CV 10-Folds) Individual ---")
for n in NAMES:
    print(f"{n:14s}: {rmspe(y_raw[ok], oof[n][ok]):.5f}")

def obj_weights(w):
    pred = sum(w[i] * oof[NAMES[i]] for i in range(len(NAMES)))
    return rmspe(y_raw[ok], pred[ok])

res = minimize(
    obj_weights,
    x0=np.ones(len(NAMES)) / len(NAMES),
    bounds=[(0, 1)] * len(NAMES),
    constraints={'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
    method='SLSQP'
)
best_w = res.x
oof_ens = sum(best_w[i] * oof[NAMES[i]] for i in range(len(NAMES)))
te_ens  = sum(best_w[i] * preds_te[NAMES[i]] for i in range(len(NAMES)))

s_apt = minimize(lambda s: rmspe(y_raw[ok & ~is_casa_tr], oof_ens[ok & ~is_casa_tr] * s[0]), x0=[0.975], bounds=[(0.93, 1.02)]).x[0]
s_cas = minimize(lambda s: rmspe(y_raw[ok & is_casa_tr], oof_ens[ok & is_casa_tr] * s[0]), x0=[0.91], bounds=[(0.82, 1.02)]).x[0]

oof_final = oof_ens * np.where(is_casa_tr, s_cas, s_apt)
te_final  = te_ens * np.where(is_casa_te, s_cas, s_apt)

print("\n--- Pesos Ótimos do Ensemble ---")
for n, w in zip(NAMES, best_w):
    print(f"Peso {n:14s}: {w:.4f}")
print(f"RMSPE (CV) Ensemble sem escala : {rmspe(y_raw[ok], oof_ens[ok]):.5f}")
print(f"Fator de Escala Apto           : {s_apt:.4f}")
print(f"Fator de Escala Casa           : {s_cas:.4f}")
print(f"RMSPE (CV) Ensemble FINAL      : {rmspe(y_raw[ok], oof_final[ok]):.5f}")

sub = pd.DataFrame({'Id': te['Id'], 'preco': te_final})
sub.to_csv('submission.csv', index=False)
print("\nArquivo 'submission.csv' salvo com sucesso!")
display(sub.head())
