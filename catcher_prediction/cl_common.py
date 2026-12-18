"""포수 리드 초구 예측 공통 모듈 (catcher_lead): 데이터·정답 정의, 채점 함수, 결과 파일 저장/불러오기

투수 분석 `../first_pitch_analysis/fp_common.py`를 복사하고 이 분석에 맞게 고친 것
    - load_data(source=): "catcher" = 포수 10명 데이터 (catcher_model.parquet, 기본) / "first_pitch" = 투수 41명 데이터 (재현 확인용)
    - first_pitches: 포수 데이터는 예측 대상 제외 규칙 (고의4구 타석·구종 의심·타자 손 모름·타석 중 포수 교체) + 묶음 ①–④ 열
    - as_of(m, row, layer): 층 0 = 투수 분석 규칙 그대로, 층 1 = 그 경기 앞 공의 구종·H/S/C만 더 남김 (README 3장 "평가 설계")
    - group_scores: 묶음별·포수별 점수 (진단용, 채택은 전체 점수로)
    - 나머지 (24칸 정의·누적표·채점·결과 파일)는 fp_common 그대로 -> 투수 분석과 같은 채점

주석의 "투수 분석 model_XX"는 cleanup 브랜치 번호 (이 분석의 model_XX와 다름)

모든 모델 노트북은 여기 함수로 데이터를 만들고 채점해야 서로 비교가 맞음

결과 폴더 규칙: results/<모델명>/
    per_pitch.parquet   공별 예측 (save_results로 저장, compare.ipynb가 자동으로 읽음)
    *.csv               그 모델의 요약 표 (자유)

per_pitch.parquet 열 규칙 (2019 검증 + 2020 평가 초구 전부, 한 공 한 행)
    필수  game_id, game_pitch_seq                       공 구분
          p_type_<구종 9개>                    구종 확률 (CLASSES 순서, 합 1)
          p_zone_<24칸>                        실전 24칸 확률 (예측 구종으로 섞은 것, 합 1)
    선택  ll_joint                             구종×칸 log loss (공별)
          ll_zone_true                         실제 구종을 알 때 24칸 log loss
          dist, nll_coord                      실전 좌표 거리(cm)·NLL
    선택 열이 없으면 그 지표만 비교에서 빠짐
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.special import log_softmax, ndtr, ndtri  # scipy.optimize는 이 PC에서 차단(_trlib DLL)되어 쓰지 않음

# ---------------------------------------------------------------- 상수
VAL_YEAR, TEST_YEAR = 2019, 2020
BALL, HALF_W = 7.4, 21.6  # 공 하나 cm, 홈플레이트 반폭 cm
MERGE = {}  # 구종 합치기 (없음)
CLASSES = ["CHUP", "CURV", "CUTT", "FAST", "FORK", "KNUC", "SINK", "SLID", "TWOS"]
HSC = ["H", "S", "C"]
RESULTS_DIR = "results"
KEYS = ["game_id", "game_pitch_seq"]

# ---------------------------------------------------------------- 24칸 위치 정의 (타자 기준, + = 몸쪽)
X_EDGES = np.array([-HALF_W - BALL, -HALF_W + BALL, 0, HALF_W - BALL, HALF_W + BALL])  # 바깥 → 몸쪽


def z_edges(top, bot):  # 높이 경계 (공마다 그 타자 존 기준)
    return np.column_stack([bot - BALL, bot + BALL, (top + bot) / 2, top - BALL, top + BALL])


def cell_name(zi, xi):
    side = "몸" if xi >= 3 else "밖"
    if zi in (0, 5) or xi in (0, 5):
        return "C_" + ("높" if zi == 5 else "낮" if zi == 0 else "") + (side if xi in (0, 5) else "")
    row = {4: "상띠", 3: "상", 2: "하", 1: "하띠"}[zi]
    col = {1: "밖띠", 2: "밖", 3: "몸", 4: "몸띠"}[xi]
    return ("H_" + row + col) if zi in (2, 3) and xi in (2, 3) else ("S_" + row + "-" + col)


CELL_NAMES = np.array([cell_name(zi, xi) for zi in range(6) for xi in range(6)])  # zi*6 + xi
ZONES = list(dict.fromkeys(CELL_NAMES))
CELL2ZONE = (CELL_NAMES[:, None] == np.array(ZONES)[None, :]).astype(float)
ZONE_GROUP = np.array([z[0] for z in ZONES])
GROUP2 = (ZONE_GROUP[:, None] == np.array(HSC)[None, :]).astype(float)  # 24칸 → H/S/C
assert len(ZONES) == 24

TYPE_IDX = {c: i for i, c in enumerate(CLASSES)}
ZONE_IDX = {z: i for i, z in enumerate(ZONES)}
P_TYPE = ["p_type_" + c for c in CLASSES]
P_ZONE = ["p_zone_" + z for z in ZONES]

# ---------------------------------------------------------------- 위치 모멘트·보정 구간
MOM = ["x", "zn", "xx", "zz", "xz"]  # 위치 모멘트 (좌우, 높이 비율, 제곱, 곱)
BINS = np.linspace(0, 1, 11)  # 보정 10% 구간


# ---------------------------------------------------------------- 데이터
SOURCES = {  # 데이터마다 다른 것: 파일, 구종 의심 표시 열 (두 전처리에서 이름과 기준이 조금 다름)
    "catcher": {"file": "catcher_model.parquet", "doubt": ["flag_fast_slow", "flag_fast_neg_z"]},
    "first_pitch": {"file": "pitch_model.parquet", "doubt": ["flag_speed_gap", "flag_fast_neg_z"], "names": "pitch_clean_full.parquet"},
}


def load_data(data_dir="", source="catcher"):  # 전체 투구 m (위치 칸·높이 비율 포함)과 투수 이름 반환, source: "catcher" (기본) / "first_pitch" (투수 분석 재현용, data_dir="../first_pitch_analysis/")
    cfg = SOURCES[source]
    m = pd.read_parquet(data_dir + cfg["file"])
    m = m.sort_values(KEYS).reset_index(drop=True)
    m["game_date"] = pd.to_datetime(m["game_id"].str[:8], format="%Y%m%d")
    m["pitch_type"] = m["pitch_kind"].replace(MERGE)
    m["same_side"] = (m["p_throws"] == m["bat_side"]).astype(int)  # 투수 손 = 타자 스탠스
    for c in ["sz_top_cm", "sz_bot_cm"]:
        m[c] = m[c].round(1)  # 존 높이 부동소수점 오차 제거
    m["label_doubt"] = m[cfg["doubt"]].any(axis=1)  # 구종 표시 의심
    assert sorted(m["pitch_type"].unique()) == CLASSES, "구종 목록이 CLASSES와 다름"

    x, z = m["plate_x_bat_cm"].to_numpy(), m["plate_z_cm"].to_numpy()
    top, bot = m["sz_top_cm"].to_numpy(), m["sz_bot_cm"].to_numpy()
    xi = np.digitize(x, X_EDGES)
    zi = (z[:, None] >= z_edges(top, bot)).sum(1)
    m["cell"] = zi * 6 + xi
    m["zone"] = CELL_NAMES[m["cell"]]
    m["zone_group"] = m["zone"].str[0]
    nan_xz = np.isnan(x) | np.isnan(z)  # 좌표 없는 공은 높이 · 좌우도 빈 값
    m["loc_h"] = np.where(nan_xz, None, np.array(["아래", "아래", "가운데", "가운데", "위", "위"], dtype=object)[np.minimum(zi, 5)])  # 높이 3: 24칸 행 (낮 · 하띠 / 하 · 상 / 상띠 · 높), 층 1용
    m["loc_s"] = np.where(nan_xz, None, np.array(["바깥", "바깥", "가운데", "가운데", "몸쪽", "몸쪽"], dtype=object)[np.minimum(xi, 5)])  # 좌우 3: 24칸 열 (밖 · 밖띠 / 존 안쪽 두 열 / 몸띠 · 몸), 타자 기준, 층 1용
    m["z_norm"] = (z - bot) / (top - bot)  # 0 = 존 아랫선, 1 = 윗선
    out = np.maximum.reduce([np.abs(x) - (HALF_W + BALL), z - (top + BALL), (bot - BALL) - z])
    m["attack"] = np.select([m["zone_group"].eq("H"), m["zone_group"].eq("S"), out <= 2 * BALL],
                            ["Heart", "Shadow", "Chase"], "Waste")  # 분석용

    if source == "catcher":  # 이름이 모델 파일에 있음
        names = m[["pitcher_id", "pitcher_nm"]].drop_duplicates().set_index("pitcher_id")["pitcher_nm"]
    else:
        names = (pd.read_parquet(data_dir + cfg["names"], columns=["pitcher_id", "pitcher_nm"])
                 .drop_duplicates().set_index("pitcher_id")["pitcher_nm"])
    m.attrs["source"] = source  # first_pitches가 제외 규칙을 고를 때 씀
    return m, names


EXCLUDE = ["ib_pa", "flag_stance_unknown", "flag_catcher_change_pa"]  # 포수 데이터 예측 대상 제외 (README 3장 "제외·보정 규칙"): 고의4구 타석, 타자 손 모름, 타석 중 포수 교체


def first_pitches(m):  # 예측 대상 초구 fp와 정답 번호, 검증·평가 행 표시 반환
    # 투수 분석 데이터: 0-0 · 구종 의심 제외 (fp_common 그대로) / 포수 데이터: + EXCLUDE 제외 + 묶음 ①–④ 열 (add_groups)
    keep = m["ball_cnt"].eq(0) & m["strike_cnt"].eq(0) & ~m["label_doubt"]
    catcher = m.attrs.get("source", "catcher") == "catcher"
    if catcher:
        keep &= ~m[EXCLUDE].astype(bool).any(axis=1)
    fp = m[keep].reset_index(drop=True)
    fp["zn"] = fp["z_norm"]
    fp["xx"], fp["zz"], fp["xz"] = fp["plate_x_bat_cm"] ** 2, fp["zn"] ** 2, fp["plate_x_bat_cm"] * fp["zn"]
    fp = fp.rename(columns={"plate_x_bat_cm": "x"})
    fp = pd.concat([fp,
                    pd.get_dummies(fp["pitch_type"]).reindex(columns=CLASSES, fill_value=0).astype(float),
                    pd.get_dummies(fp["zone"]).reindex(columns=ZONES, fill_value=0).astype(float)], axis=1)
    y_type = fp["pitch_type"].map(TYPE_IDX).to_numpy()
    y_zone = fp["zone"].map(ZONE_IDX).to_numpy()
    val = fp["season"].eq(VAL_YEAR).to_numpy()
    test = fp["season"].eq(TEST_YEAR).to_numpy()
    if catcher:
        fp = add_groups(fp)
    return fp, y_type, y_zone, val, test


# ---------------------------------------------------------------- 묶음 ①–④ (README 3장 "평가 설계", EDA)
GROUP_HL = 35.4  # 최근 무게 반감기 (그 투수 초구 수 기준, 투수 분석 B4 반감기로 고정)
GROUPS = ["①a 기록 0", "①b 기록 1–29", "② 비중 <50%", "③ 비중 ≥90%", "④ 나머지"]
GROUP_COLS = ["n_prior", "n_pc", "share", "share_decay", "grp"]  # 결과 파일에 같이 저장할 원래 값 (기준을 바꿔도 다시 채점만)


def add_groups(fp):  # 예측 대상 초구에 묶음 열 붙이기 (fp 순서 그대로) -> 전날까지만 셈 (같은 날 제외)
    #   n_prior     전날까지 그 투수 예측 대상 초구 수
    #   n_pc        전날까지 그 투수 × 오늘 포수 초구 수
    #   share       n_pc / n_prior (단순 비중)
    #   share_decay 최근 무게 비중: 그 투수 초구를 순서대로 반감 GROUP_HL구 무게로 셌을 때 오늘 포수 몫 (주전 교체를 빨리 반영)
    #   grp         기록 0 / 1–29 -> ①a·①b, 30+는 share_decay <50% ② · ≥90% ③ · 나머지 ④
    fp = fp.copy()
    d = fp[["pitcher_id", "catcher_id", "game_date", "game_id", "game_pitch_seq"]].assign(_r=np.arange(len(fp)))
    d = d.sort_values(["pitcher_id", "game_date", "game_id", "game_pitch_seq"])
    d["w"] = np.exp2(d.groupby("pitcher_id").cumcount() / GROUP_HL)  # 나중 공일수록 무게 큼 (비율이라 기준점 무관)
    d["one"] = 1.0
    def before(keys, col):  # 전날까지 합 (그날 합을 빼서 같은 날 제외)
        day = d.groupby(keys + ["game_date"])[col].sum()
        cum = day.groupby(level=list(range(len(keys)))).cumsum() - day
        return cum.reindex(pd.MultiIndex.from_frame(d[keys + ["game_date"]])).to_numpy()
    d["n_prior"], d["n_pc"] = before(["pitcher_id"], "one"), before(["pitcher_id", "catcher_id"], "one")
    w_p, w_pc = before(["pitcher_id"], "w"), before(["pitcher_id", "catcher_id"], "w")
    with np.errstate(invalid="ignore", divide="ignore"):
        d["share"] = np.where(d["n_prior"] > 0, d["n_pc"] / d["n_prior"], np.nan)
        d["share_decay"] = np.where(w_p > 0, w_pc / w_p, np.nan)
    d["grp"] = np.select([d["n_prior"].eq(0), d["n_prior"].lt(30), d["share_decay"].lt(0.5), d["share_decay"].ge(0.9)], GROUPS[:4], GROUPS[4])
    d = d.sort_values("_r")
    for c in GROUP_COLS:
        fp[c] = d[c].to_numpy()
    return fp


# ---------------------------------------------------------------- 전날까지 누적
_TABLES = {}


def prior_table(data, keys, cols, half_life=None, weight=None, season_f=1.0, cache=True):
    """그룹·경기 날짜별 누적 합계 S, 개수 N (half_life: 공 N개마다 가중치 절반)
    weight: 공마다 무게 열 이름 (None = 모두 1, 경기 안 공끼리 비슷한 만큼 줄여 셀 때, 투수 분석 궤적 모델에서 씀 -> cleanup에는 없음)
    season_f: 새 시즌 첫 경기 전에 지난 시즌까지 누적 S·N에 곱하는 배수 (1 = 그대로, 투수 분석 model_06부터 시즌 초)
      -> 조회할 때도 같은 값을 lookup(season_f=)에 넘겨야 함 (마지막 기록이 지난 시즌이면 거기서 곱함)
    cache: 캐시 키가 id(data)라 함수 안에서 매번 새로 만드는 임시 데이터는 cache=False (사라진 객체 id를 새 객체가 받으면 옛 표를 씀, 투수 분석 model_07에서 발견)"""
    ck = (id(data), tuple(keys), tuple(cols), half_life, weight, season_f)
    if cache and ck in _TABLES:
        return _TABLES[ck]
    d = data.sort_values(["game_date", "game_id", "game_pitch_seq"])
    X = d[cols].to_numpy(float)
    ok = ~np.isnan(X)
    X = np.where(ok, X, 0.0)
    if weight is not None:
        wt = d[weight].to_numpy(float)[:, None]  # 공마다 무게
        X, ok = X * wt, ok * wt  # 합계·개수 모두 무게만큼
    dates = d["game_date"].to_numpy()
    seasons = d["game_date"].dt.year.to_numpy()  # 시즌 = 경기 날짜 연도
    decay = 0.5 ** (1 / half_life) if half_life else 1.0
    recs = []
    for key, idx in d.groupby(keys, sort=False).indices.items():
        key = key if isinstance(key, tuple) else (key,)
        S, N = np.zeros(len(cols)), np.zeros(len(cols))
        dd, ss = dates[idx], seasons[idx]
        starts = np.flatnonzero(np.r_[True, dd[1:] != dd[:-1]])
        for j, (s, e) in enumerate(zip(starts, np.r_[starts[1:], len(idx)])):
            if season_f != 1.0 and j > 0 and ss[s] != ss[starts[j - 1]]:
                S, N = S * season_f, N * season_f  # 새 시즌 첫 경기 -> 지난 시즌까지 누적 무게 줄임
            blk = idx[s:e]
            w = decay ** np.arange(len(blk) - 1, -1, -1)
            S = S * decay ** len(blk) + w @ X[blk]
            N = N * decay ** len(blk) + w @ ok[blk]
            recs.append((*key, dd[s], ss[s], *S, *N))
    t = pd.DataFrame(recs, columns=keys + ["game_date", "_season"] + ["S_" + c for c in cols] + ["N_" + c for c in cols])
    for k in keys + ["game_date"]:
        t[k] = t[k].astype(data[k].dtype)
    t = t.sort_values("game_date")
    if cache:
        _TABLES[ck] = t
    return t


def lookup(table, query, keys, cols, season_f=1.0):
    """각 행의 경기 날짜 전날까지 누적 S, N (같은 날 제외, 기록 없으면 0)
    season_f: prior_table과 같은 값, 마지막 기록이 지난 시즌이면 (= 이번 시즌 첫 경기) S·N에 곱함"""
    q = query[keys + ["game_date"]].copy()
    q["_row"] = np.arange(len(q))
    r = pd.merge_asof(q.sort_values("game_date"), table, on="game_date", by=keys,
                      allow_exact_matches=False).sort_values("_row")
    S, N = r[["S_" + c for c in cols]].fillna(0).to_numpy(), r[["N_" + c for c in cols]].fillna(0).to_numpy()
    if season_f != 1.0:
        f = np.where(r["_season"].notna() & (r["_season"] != r["game_date"].dt.year), season_f, 1.0)[:, None]
        S, N = S * f, N * f
    return S, N


def shrink(S, N, prior, k):
    return (S + k * prior) / (N + k)  # 표본이 적으면 상위 그룹 값 쪽으로


# ---------------------------------------------------------------- 확률 채점
def prob_metrics(P, y, ks=(1, 2, 3)):
    p_true = P[np.arange(len(P)), y]
    rank = (P > p_true[:, None]).sum(1)
    res = {"logloss": -np.log(np.clip(p_true, 1e-12, None)).mean()}
    res.update({f"top{k}": (rank < k).mean() for k in ks})
    return res


def zone_metrics(P, y):
    r = prob_metrics(P, y, ks=(1, 3, 5))
    g = prob_metrics(P @ GROUP2, pd.Series(ZONE_GROUP[y]).map({"H": 0, "S": 1, "C": 2}).to_numpy(), ks=(1,))
    r.update({"H/S/C logloss": g["logloss"], "H/S/C 정확도": g["top1"]})
    return r


def class_report(y, yhat, labels):
    """1등 예측 기준 precision·recall·F1, 전체 지표, 비율 혼동행렬 (행 = 실제)"""
    K = len(labels)
    cm = np.zeros((K, K), int)
    np.add.at(cm, (y, yhat), 1)
    tp, true_n, pred_n = np.diag(cm), cm.sum(1), cm.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        rep = pd.DataFrame({"실제 개수": true_n, "예측 개수": pred_n, "precision": tp / pred_n,
                            "recall": tp / true_n, "F1": 2 * tp / (true_n + pred_n)}, index=labels)
    rep = rep[rep["실제 개수"] > 0]
    rep["F1"] = rep["F1"].fillna(0)
    total = {"accuracy": tp.sum() / len(y), "balanced accuracy": rep["recall"].mean(), "macro F1": rep["F1"].mean()}
    cmn = pd.DataFrame(cm / np.maximum(true_n[:, None], 1), index=labels, columns=labels).loc[rep.index, rep.index]
    return rep, total, cmn


# ---------------------------------------------------------------- 위치 채점
def gauss(M, q):
    """모멘트(x, zn, xx, zz, xz) → 2차원 정규분포 (중심 cm, 분산, 공분산)"""
    mx, mz, xx, zz, xz = M[:, :5].T
    h = (q["sz_top_cm"] - q["sz_bot_cm"]).to_numpy()
    vx = np.maximum(xx - mx ** 2, 4.0)
    vz = np.maximum(zz - mz ** 2, 1e-3) * h ** 2
    c = (xz - mx * mz) * h
    c = np.clip(c, -0.99 * np.sqrt(vx * vz), 0.99 * np.sqrt(vx * vz))
    return mx, q["sz_bot_cm"].to_numpy() + mz * h, vx, vz, c


def coord_metrics(g, q):
    mx, mz, vx, vz, c = g
    dx, dz = q["x"].to_numpy() - mx, q["plate_z_cm"].to_numpy() - mz
    det = vx * vz - c ** 2
    nll = 0.5 * ((vz * dx ** 2 - 2 * c * dx * dz + vx * dz ** 2) / det + np.log(det)) + np.log(2 * np.pi)
    dist = np.hypot(dx, dz)
    return {"평균거리 cm": dist.mean(), "중앙거리 cm": np.median(dist),
            "RMSE x": np.sqrt((dx ** 2).mean()), "RMSE z": np.sqrt((dz ** 2).mean()), "NLL": nll.mean()}


def log_dens(g, q):
    """실제 공 위치의 로그 확률밀도 = −(coord_metrics의 NLL)"""
    mx, mz, vx, vz, c = g
    dx, dz = q["x"].to_numpy() - mx, q["plate_z_cm"].to_numpy() - mz
    det = vx * vz - c ** 2
    return -0.5 * ((vz * dx ** 2 - 2 * c * dx * dz + vx * dz ** 2) / det + np.log(det)) - np.log(2 * np.pi)


def zone_from_gauss(g, q):
    """정규분포 → 24칸 확률 (좌우·높이 독립 가정)"""
    mx, mz, vx, vz, _ = g
    ex = np.r_[-np.inf, X_EDGES, np.inf]
    Px = np.diff(ndtr((ex[None, :] - mx[:, None]) / np.sqrt(vx)[:, None]), axis=1)
    inf = np.full(len(q), np.inf)
    ez = np.column_stack([-inf, z_edges(q["sz_top_cm"].to_numpy(), q["sz_bot_cm"].to_numpy()), inf])
    Pz = np.diff(ndtr((ez - mz[:, None]) / np.sqrt(vz)[:, None]), axis=1)
    return (Pz[:, :, None] * Px[:, None, :]).reshape(len(q), 36) @ CELL2ZONE


def zone_from_gauss_cov(g, q, m=32):
    """정규분포 → 24칸 확률 (좌우·높이 공분산 반영, 투수 분석 model_03부터)
    P(칸) = ∫ 좌우 구간 P(x) · P(높이 구간 | x) dx, 좌우 누적확률 위에서 가우스-르장드르 m점"""
    mx, mz, vx, vz, c = g  # 중심 (좌우, 높이 cm), 분산, 공분산
    sx, sz = np.sqrt(vx), np.sqrt(vz)  # 표준편차
    rho = c / (sx * sz)  # 좌우·높이 상관계수 (gauss에서 ±0.99로 잘려 있음)
    sd_c = sz * np.sqrt(1 - rho ** 2)  # 좌우를 알 때 높이 표준편차
    ux = ndtr((np.r_[-np.inf, X_EDGES, np.inf][None, :] - mx[:, None]) / sx[:, None])  # 좌우 경계 7개의 누적확률 (n, 7)
    t, w = np.polynomial.legendre.leggauss(m)  # [-1, 1] 구간 가우스-르장드르 점·가중치 (m개)
    u = ux[:, :-1, None] + (ux[:, 1:, None] - ux[:, :-1, None]) * (t + 1) / 2  # 좌우 구간 6개마다 누적확률 위의 적분 점 (n, 6, m)
    du = (ux[:, 1:] - ux[:, :-1])[:, :, None] * w / 2  # 각 점이 맡는 확률 (n, 6, m), 구간별 합 = 그 좌우 구간 확률
    e = ndtri(np.clip(u, 1e-15, 1 - 1e-15))  # 그 점의 좌우 표준화 값 (누적확률 -> 표준정규 값)
    mu_c = mz[:, None, None] + (rho * sz)[:, None, None] * e  # 좌우를 알 때 높이 중심 (n, 6, m)
    inf = np.full(len(q), np.inf)
    ez = np.column_stack([-inf, z_edges(q["sz_top_cm"].to_numpy(), q["sz_bot_cm"].to_numpy()), inf])  # 높이 경계 (n, 7), 그 타자 존 기준
    Fz = ndtr((ez[:, None, None, :] - mu_c[..., None]) / sd_c[:, None, None, None])  # 높이 경계의 조건부 누적확률 (n, 6, m, 7)
    Pz = np.diff(Fz, axis=3)  # 높이 구간 6개의 조건부 확률 (n, 6, m, 6)
    P36 = np.einsum("nxk,nxkz->nzx", du, Pz).reshape(len(q), 36)  # 적분 점 합 → 36칸 (zi*6 + xi, CELL_NAMES 순서)
    return P36 @ CELL2ZONE  # 36칸 → 24칸 (바깥 칸 합치기)


def as_type(q, t):
    """구종만 t로 바꾼 사본 (t: 구종 이름 하나 또는 공마다 이름 배열)"""
    qt = q.copy()
    qt["pitch_type"] = pd.Series(np.broadcast_to(t, len(q)), index=q.index).astype(q["pitch_type"].dtype)
    return qt


# ---------------------------------------------------------------- 보정
def calib(p, hit):
    """10% 구간별 예측 평균 vs 실제 비율, ECE"""
    b = np.clip(np.digitize(p, BINS) - 1, 0, len(BINS) - 2)
    t = (pd.DataFrame({"b": b, "p": p, "hit": hit}).groupby("b")
         .agg(공수=("p", "size"), 예측평균=("p", "mean"), 실제비율=("hit", "mean")))
    t.index = [f"{BINS[i]:.0%}~{BINS[i + 1]:.0%}" for i in t.index]
    t["차이"] = t["실제비율"] - t["예측평균"]
    return t, (t["공수"] * t["차이"].abs()).sum() / t["공수"].sum()


def calib_report(P, y, labels):
    tables, rows = {}, []
    for k, lab in enumerate(labels):
        tables[lab], e = calib(P[:, k], y == k)
        rows.append({"항목": lab, "실제 비율": (y == k).mean(), "예측 평균": P[:, k].mean(), "ECE": e})
    hit = P.argmax(1) == y
    tables["1등 예측"], e = calib(P.max(1), hit)
    rows.append({"항목": "1등 예측", "실제 비율": hit.mean(), "예측 평균": P.max(1).mean(), "ECE": e})
    return pd.DataFrame(rows).set_index("항목"), tables


def calib_plot(tables, title, ax, show=None, min_n=30):
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    for lab, t in tables.items():
        if show is not None and lab not in show:
            continue
        t = t[t["공수"] >= min_n]
        ax.plot(t["예측평균"], t["실제비율"], marker="o", ms=3, lw=2.5 if lab == "1등 예측" else 1,
                color="black" if lab == "1등 예측" else None, label="top1" if lab == "1등 예측" else lab)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="predicted", ylabel="observed", title=title)
    ax.legend(fontsize=7)


def brier_decomp(P, y, labels, bins=BINS):
    """항목별 Brier = 보정 오차 − 구분력 + 불확실성 (구간 기준 근사)"""
    rows = []
    for k, lab in enumerate(labels):
        p, o = P[:, k], (y == k).astype(float)
        b = np.clip(np.digitize(p, bins) - 1, 0, len(bins) - 2)
        g = pd.DataFrame({"b": b, "p": p, "o": o}).groupby("b").agg(n=("p", "size"), pm=("p", "mean"), om=("o", "mean"))
        N, obar = len(p), o.mean()
        rows.append({"항목": lab, "Brier": np.mean((p - o) ** 2),
                     "보정 오차": (g.n * (g.pm - g.om) ** 2).sum() / N,
                     "구분력": (g.n * (g.om - obar) ** 2).sum() / N,
                     "불확실성": obar * (1 - obar)})
    t = pd.DataFrame(rows).set_index("항목")
    t.loc["합계"] = t.sum()
    return t


def fit_recal(P, y, iters=50):
    """재보정 softmax(a × log P + b)를 Newton법으로 맞춘 함수 반환"""
    L = np.log(np.clip(P, 1e-12, None))
    n, K = P.shape
    Y = np.eye(K)[y]
    G = np.concatenate([L[:, :, None], np.broadcast_to(np.eye(K), (n, K, K))], 2)
    loss = lambda th: -log_softmax(th[0] * L + th[1:], axis=1)[np.arange(n), y].mean()
    th = np.r_[1.0, np.zeros(K)]
    for _ in range(iters):
        S = np.exp(log_softmax(th[0] * L + th[1:], axis=1))
        grad = np.einsum("nk,nkp->p", S - Y, G) / n
        W = S[:, :, None] * np.eye(K) - S[:, :, None] * S[:, None, :]
        H = np.einsum("nkp,nkl,nlq->pq", G, W, G) / n + 1e-6 * np.eye(K + 1)
        step, f0 = np.linalg.solve(H, grad), loss(th)
        t = 1.0
        while loss(th - t * step) > f0 and t > 1e-4:
            t /= 2
        th = th - t * step
        if np.abs(t * step).max() < 1e-8:
            break
    return lambda Pn: np.exp(log_softmax(th[0] * np.log(np.clip(Pn, 1e-12, None)) + th[1:], axis=1))


def recal_report(Pv, yv, Pt_, yt_):
    """검증 연도로 재보정을 맞추고 평가 연도에 적용"""
    f = fit_recal(Pv, yv)
    ll = lambda P, y: -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None)).mean()
    raw, rec = ll(Pt_, yt_), ll(f(Pt_), yt_)
    return {"log loss (원래)": raw, "log loss (재보정 후)": rec, "보정으로 줄일 수 있던 몫": raw - rec}


# ---------------------------------------------------------------- 실전 출력
def show_types(P, thr=0.8, k=None):
    """공마다 보여 줄 구종 (확률 높은 순으로 누적 thr까지, k를 주면 상위 k개 고정)"""
    order = np.argsort(-P, 1)
    if k is None:
        cum = np.take_along_axis(P, order, 1).cumsum(1)
        k = (cum < thr).sum(1) + 1
    show = np.zeros(P.shape, bool)
    np.put_along_axis(show, order, np.arange(P.shape[1])[None, :] < np.reshape(k, (-1, 1)), 1)
    return show


# ---------------------------------------------------------------- 2단계 변수 (구종 모델 입력)
# 정보 규칙 (README 3장 "평가 설계"): 경기 기록은 그 공 앞까지, 트래킹은 전날까지 (같은 날 더블헤더 1차전 트래킹도 X)
# 경기 기록 열: 사람이 현장에서 바로 아는 값 (나머지 열은 전부 트래킹으로 봄)
GAME_COLS = ["game_id", "season", "game_date", "game_pitch_seq", "pa_id", "inning_no", "half_inning", "batting_team", "lineup_slot", "slot_turn",
             "pitcher_id", "batter_id", "catcher_id", "p_throws", "bat_side", "same_side", "strike_cnt", "ball_cnt",
             "out_cnt", "1b", "2b", "3b", "score_away", "score_home", "park_id",
             "def_team", "pitch_of_pa", "pitcher_nm", "catcher_nm"]  # 뒤 4개: 포수 데이터에만 있는 경기 기록 열 (catcher_lead에서 더함)
# ib_pa(고의4구 타석)는 타석이 끝나야 아는 값(how == IB)이라 GAME_COLS에 넣지 않음 -> as_of가 오늘 값을 비워서 변수로 쓰면 check_no_future에 잡힘, 예측 대상 제외(EXCLUDE)에만 씀
LAYER1_COLS = ["pitch_kind", "pitch_type", "zone_group", "loc_h", "loc_s"]  # 층 1: 그 경기 앞 공에서 더 아는 것 = 구종 + H/S/C + 높이 3 · 좌우 3 (README 3장 "평가 설계")
RESULT_COLS = ["pitch_call", "pa_event", "fielding_seq", "batter_dest"]  # 경기 기록이지만 그 공의 결과 (그 공 자신에게는 미래)
A_COLS = ["pc", "tto", "starter", "inning_no", "out_cnt", "1b", "2b", "3b", "lineup_slot", "sdiff"]  # A 이번 타석 상황


def situation_features(m, q):
    """A 이번 타석 상황 (투수 분석 model_05부터): 경기 기록만, 그 공 앞 정보
    m: 모든 공 (구종 의심 공 포함, 투구 수 세는 데 씀), q: 변수를 붙일 공 (KEYS 포함, 보통 초구) -> q 순서의 (len(q), A_COLS)
      pc       그 경기 그 투수의 앞선 투구 수 (0 = 그 경기 첫 타자)
      tto      같은 타자 몇 번째 대결 (그 경기, 이 타석 포함)
      starter  그 경기 이 투수의 첫 공이 1회 = 선발
      sdiff    투수 팀 기준 점수 차 (투구 전)
      나머지   그 공 행의 투구 전 상태 (이닝, 아웃, 주자, 타순)"""
    mm = m[GAME_COLS].sort_values(KEYS)
    g = mm.groupby(["game_id", "pitcher_id"], sort=False)
    gb = mm.groupby(["game_id", "pitcher_id", "batter_id"], sort=False)
    new_pa = mm["pa_id"].ne(gb["pa_id"].shift()).astype(int)  # 같은 타자와 새 타석 시작 (자기 앞 행과 비교)
    ctx = pd.DataFrame({
        "pc": g.cumcount(),  # 앞선 공 수 (자기 앞 행만 셈)
        "starter": g["inning_no"].transform("first").eq(1).astype(int),  # 그 경기 첫 공 (자기 이전 행)
        "tto": new_pa.groupby([mm["game_id"], mm["pitcher_id"], mm["batter_id"]], sort=False).cumsum(),  # 같은 타자 몇 번째 대결
        "sdiff": np.where(mm["half_inning"].eq("T"), mm["score_home"] - mm["score_away"], mm["score_away"] - mm["score_home"]),
    }, index=mm.index)
    keep = ["inning_no", "out_cnt", "1b", "2b", "3b", "lineup_slot"]
    X = q[KEYS].merge(pd.concat([mm[KEYS + keep], ctx], axis=1), on=KEYS, how="left", validate="one_to_one")
    X.index = q.index
    return X[A_COLS]


GAP_COLS = ["gap_before"]  # A에 같이 넣는 "앞에 빠진 구간 있음" 표시 (catcher_lead model_12부터)


def gap_features(m, q):  # q 순서의 (len(q), GAP_COLS) DataFrame, 경기 기록만 (eda 5-2 정의)
    # gap_before = 1: 그 수비 팀-경기에서 이 타석 앞에 데이터가 빠진 구간이 있음 -> 투구 수·같은 타자 몇 번째·앞 타석이 덜 세어졌을 수 있음
    #   ① 포수가 경기 중간부터 앉음 (팀-경기 첫 타석이 1회·타순 1번·무사가 아님) ② 앞 타석들 사이에 빠진 타석 (타순이 건너뜀, 이닝이 2개 넘게 건너뜀)
    mm = m[GAME_COLS].sort_values(KEYS)
    pa = (mm.groupby("pa_id", sort=False)
          .agg(game_id=("game_id", "first"), def_team=("def_team", "first"), game_pitch_seq=("game_pitch_seq", "first"), inning_no=("inning_no", "first"),
               lineup_slot=("lineup_slot", "first"), batter=("batter_id", "first"), out_cnt=("out_cnt", "first"))
          .sort_values(["game_id", "game_pitch_seq"]))  # 타석마다 첫 공의 상태, 경기 안 순서대로
    g = pa.groupby(["game_id", "def_team"], sort=False)
    nb, nbat, ninn = g["lineup_slot"].shift(-1), g["batter"].shift(-1), g["inning_no"].shift(-1)  # 같은 팀-경기의 다음 타석 (이 타석 다음, 지금 공 이전에 이미 있는 행)
    miss = np.where(nbat.eq(pa["batter"]), 0, (nb - pa["lineup_slot"] - 1) % 9)  # 다음 타석 전에 빠진 타석 수 (같은 타자가 이어지면 0)
    miss = np.where(nb.isna(), 0, miss)
    gap_after = pd.Series((miss > 0) | ((ninn - pa["inning_no"]) > 1).to_numpy(), index=pa.index)  # 이 타석 뒤에 빠진 구간
    first = g.head(1)
    started = (first["inning_no"].eq(1) & first["lineup_slot"].eq(1) & first["out_cnt"].eq(0))  # 그 포수가 경기 시작부터 앉음
    st = pd.Series(started.to_numpy(), index=pd.MultiIndex.from_frame(first[["game_id", "def_team"]]))
    pa_started = st.reindex(pd.MultiIndex.from_frame(pa[["game_id", "def_team"]])).to_numpy()
    before = gap_after.groupby([pa["game_id"], pa["def_team"]], sort=False).transform(lambda s: s.shift(fill_value=False).cumsum() > 0)  # 이 타석 앞의 타석 뒤에 빠진 구간
    pa["gap_before"] = ((~pa_started.astype(bool)) | before.to_numpy()).astype(int)
    X = q[KEYS].merge(mm[KEYS + ["pa_id"]], on=KEYS, how="left", validate="one_to_one").merge(
        pa[["gap_before"]], left_on="pa_id", right_index=True, how="left")
    X.index = q.index
    return X[GAP_COLS]


HIST_MIX_HL = 200.0  # 모든 카운트 배합 반감기 (공 수)


def pitcher_history_features(m, q, mix_hl=HIST_MIX_HL):
    """C 투수 이력 (투수 분석 model_07부터): 경기 기록은 그 경기 전, 트래킹(구종)은 전날까지 -> q 순서의 DataFrame
      rest          직전 등판(이전 날짜)과의 간격 (일, 첫 등판은 빈 값)
      role_change   직전 등판과 선발/불펜이 다름 (1/0, 첫 등판은 빈 값), 선발 = 그 경기 첫 공이 1회 (경기 전 발표)
      mix_all_<구종>  모든 카운트 구종 배합 (전날까지, 반감 mix_hl구, 구종 의심 공 제외)
      mix_last_<구종> 직전 날짜 경기의 모든 카운트 구종 배합 (그 경기 공이 없으면 빈 값)"""
    mm = m.sort_values(KEYS)
    gd = (mm.groupby(["pitcher_id", "game_id"], sort=False)
          .agg(game_date=("game_date", "first"), starter=("inning_no", "first")).reset_index().sort_values("game_date"))
    gd["starter"] = gd["starter"].eq(1).astype(int)  # 그 경기 첫 공이 1회
    prev = gd[["pitcher_id", "game_date", "starter"]].rename(columns={"starter": "prev_starter"}).assign(prev_date=gd["game_date"])
    gd = pd.merge_asof(gd, prev, on="game_date", by="pitcher_id", allow_exact_matches=False)  # 이전 날짜 등판 (같은 날 1차전 X)
    gd["rest"] = (gd["game_date"] - gd["prev_date"]).dt.days
    gd["role_change"] = np.where(gd["prev_starter"].isna(), np.nan, (gd["starter"] != gd["prev_starter"]).astype(float))
    X = q[["pitcher_id", "game_id"]].merge(gd[["pitcher_id", "game_id", "rest", "role_change"]], on=["pitcher_id", "game_id"],
                                            how="left", validate="many_to_one")
    X.index = q.index
    ok = mm[mm["label_doubt"].eq(False)].copy()  # 구종 의심 공 제외 (빈 값 = 오늘 트래킹 -> 제외)
    ok[CLASSES] = (ok["pitch_type"].to_numpy()[:, None] == np.array(CLASSES)[None, :]).astype(float)
    S, N = lookup(prior_table(ok, ["pitcher_id"], CLASSES, mix_hl, cache=False), q, ["pitcher_id"], CLASSES)  # ok는 매번 새 객체 -> 캐시 X
    with np.errstate(invalid="ignore"):
        X[["mix_all_" + c for c in CLASSES]] = np.where(N > 0, S / np.where(N > 0, N, 1), np.nan)
    lg = (ok.groupby(["pitcher_id", "game_id"]).agg(game_date=("game_date", "first"), **{c: (c, "mean") for c in CLASSES})
          .reset_index().sort_values("game_date"))
    qq = q[["pitcher_id", "game_date"]].assign(_r=np.arange(len(q))).sort_values("game_date")
    last = pd.merge_asof(qq, lg.drop(columns="game_id"), on="game_date", by="pitcher_id", allow_exact_matches=False).sort_values("_r")
    X[["mix_last_" + c for c in CLASSES]] = last[CLASSES].to_numpy()  # 직전 날짜 경기 (전날까지)
    return X.drop(columns=["pitcher_id", "game_id"])


SWING = ["S", "F", "H", "W", "V"]  # 스윙한 결과 (헛스윙·파울·타격·번트 파울·번트 헛스윙)


def opponent_features(m, q, swing_k=20.0):
    """D 상대 (투수 분석 model_07부터, 경기 기록만): q 순서의 DataFrame
      home       이 투수 팀이 홈 (초 수비)
      bat_swing  그 타자의 전날까지 0-0 공 스윙률 (41명 투수 공만, 그 공 전날까지 리그 0-0 스윙률 쪽으로 swing_k구 당김)
      bat_n      그 타자의 전날까지 0-0 공 수"""
    X = pd.DataFrame({"home": q["half_inning"].eq("T").astype(int)}, index=q.index)
    m00 = m.loc[m["ball_cnt"].eq(0) & m["strike_cnt"].eq(0), ["batter_id", "game_date", "game_id", "game_pitch_seq"]].copy()
    m00["swing"] = m.loc[m00.index, "pitch_call"].isin(SWING).astype(float)  # 결과 열이 빈 값(그 공 자신)이면 False지만 같은 날이라 안 셈
    S, N = lookup(prior_table(m00, ["batter_id"], ["swing"], cache=False), q, ["batter_id"], ["swing"])  # m00은 매번 새 객체
    m00["_all"] = 1
    Sa, Na = lookup(prior_table(m00, ["_all"], ["swing"], cache=False), q.assign(_all=1), ["_all"], ["swing"])
    lg = np.where(Na[:, 0] > 0, Sa[:, 0] / np.maximum(Na[:, 0], 1), 0.35)  # 리그 0-0 스윙률: 공마다 그 공의 전날까지 (기록 없으면 0.35)
    X["bat_swing"] = (S[:, 0] + swing_k * lg) / (N[:, 0] + swing_k)
    X["bat_n"] = N[:, 0]
    return X


def group_residual(data, P, keys, q, k=50.0, prefix="enc"):
    """그룹(타자·상대 팀 등)별 전날까지 (실제 원-핫 − P) 합 / (공 수 + k) -> q 순서의 (len(q), 9) DataFrame (투수 분석 model_07부터)
    = 그 그룹을 만났을 때 지금 확률 P가 구종별로 빗나간 정도 (기록 적으면 0 쪽으로)
    data: P와 같은 순서의 초구 (fp 일부), P: (len(data), 9) 그 공의 전날까지 정보로 만든 확률 (예: B4), 빈 값 행은 안 셈"""
    R = data[KEYS + keys + ["game_date"]].copy()
    R[["r_" + c for c in CLASSES]] = data[CLASSES].to_numpy() - P  # 잔차 (P가 빈 값이면 빈 값 -> prior_table이 안 셈)
    cols = ["r_" + c for c in CLASSES]
    S, N = lookup(prior_table(R, keys, cols, cache=False), q, keys, cols)  # R은 매번 새 객체 -> 캐시 X
    return pd.DataFrame(S / (N[:, :1] + k), index=q.index, columns=[f"{prefix}_{c}" for c in CLASSES])


FIRST_RES = {"B": "볼", "T": "루킹", "S": "헛스윙", "V": "헛스윙", "F": "파울", "W": "파울", "H": "인플레이"}  # 앞 타석 초구 결과 묶음
HOW_GRP = {**{h: "안타" for h in ["H1", "H2", "H3", "HI", "HB"]}, "HR": "홈런", **{h: "볼넷·사구" for h in ["BB", "IB", "HP"]},
           **{h: "삼진" for h in ["KK", "KN", "KW", "KB", "KP"]}}  # 앞 타석 결과 묶음 (나머지 = 아웃·기타)
FIRST_CATS = ["없음", "볼", "루킹", "헛스윙", "파울", "인플레이"]
HOW_CATS = ["없음", "안타", "홈런", "볼넷·사구", "삼진", "아웃·기타"]


def game_flow_features(m, q):
    """B 오늘 경기 흐름 (투수 분석 model_07부터, 경기 기록만): 같은 경기·같은 투수의 그 타석 앞 정보 -> q 순서의 DataFrame
      ball_rate        그 경기 앞선 공 중 볼 비율 (앞 공 없으면 빈 값)
      fs_rate          그 경기 앞 타석들의 초구 스트라이크(볼 아님) 비율 (앞 타석 없으면 빈 값)
      prev_first_<결과> 바로 앞 타석 초구 결과 원-핫 (없음 = 그 경기 첫 타자)
      prev_how_<결과>   바로 앞 타석 결과 원-핫 (없음 = 그 경기 첫 타자)"""
    mm = m[GAME_COLS + RESULT_COLS].sort_values(KEYS)
    g = mm.groupby(["game_id", "pitcher_id"], sort=False)
    isB = mm["pitch_call"].eq("B").astype(float)
    pc = g.cumcount()
    ball_rate = (isB.groupby([mm["game_id"], mm["pitcher_id"]], sort=False).cumsum() - isB) / pc.replace(0, np.nan)  # 자기 공 빼고 앞 공만
    pa = (mm.groupby(["game_id", "pitcher_id", "pa_id"], sort=False)
          .agg(first_res=("pitch_call", "first"), pa_event=("pa_event", "last"), p0=("game_pitch_seq", "min")).reset_index().sort_values(["game_id", "p0"]))
    pa["first_g"] = pa["first_res"].map(FIRST_RES)
    pa["how_g"] = pa["pa_event"].map(HOW_GRP).fillna("아웃·기타")
    gp = pa.groupby(["game_id", "pitcher_id"], sort=False)
    pa["prev_first"] = gp["first_g"].shift().fillna("없음")  # 바로 앞 타석 (자기 타석 X)
    pa["prev_how"] = gp["how_g"].shift().fillna("없음")
    strike = pa["first_g"].ne("볼").astype(float)
    pa["fs_rate"] = (strike.groupby([pa["game_id"], pa["pitcher_id"]], sort=False).cumsum() - strike) / gp.cumcount().replace(0, np.nan)  # 앞 타석만
    X = (q[KEYS + ["pitcher_id"]]
         .merge(mm[KEYS + ["pa_id"]].assign(ball_rate=ball_rate.to_numpy()), on=KEYS, how="left", validate="one_to_one")
         .merge(pa[["game_id", "pitcher_id", "pa_id", "prev_first", "prev_how", "fs_rate"]], on=["game_id", "pitcher_id", "pa_id"], how="left"))
    X.index = q.index
    out = X[["ball_rate", "fs_rate"]].copy()
    for c in FIRST_CATS:
        out["prev_first_" + c] = X["prev_first"].eq(c).astype(int)
    for c in HOW_CATS:
        out["prev_how_" + c] = X["prev_how"].eq(c).astype(int)
    return out


RECENT_COLS = {"strike": "스트라이크 비율", "whiff": "헛스윙 비율", "velo": "구속", "spin": "회전수"}  # 구종별 최근 효과 항목


def pitch_type_recent_features(m, q, hl_recent=30.0, hl_long=300.0):
    """구종별 최근 효과 (투수 분석 model_08부터, 트래킹 전날까지): 투수×구종 최근(반감 hl_recent구) − 평소(반감 hl_long구) -> q 순서의 DataFrame
      rec_<항목>_<구종>: 항목 = strike(볼 아님 비율)·whiff(헛스윙 비율)·velo(초속 km/h)·spin(회전수), 모든 카운트·구종 의심 공 제외
      그 구종 기록이 없으면 빈 값 -> 결과(strike·whiff)는 경기 기록이지만 구종이 트래킹이라 전날까지"""
    ok = m[m["label_doubt"].eq(False)].copy()  # 구종 의심 공 제외 (빈 값 = 오늘 트래킹 -> 제외)
    ok["pt"] = ok["pitch_type"].astype(str)
    ok["strike"] = (~ok["pitch_call"].eq("B")).astype(float)
    ok["whiff"] = ok["pitch_call"].isin(["S", "V"]).astype(float)
    ok["velo"], ok["spin"] = ok["velo_release"].astype(float), ok["spin_rpm"].astype(float)
    cols = list(RECENT_COLS)
    qq = pd.concat([q[["pitcher_id", "game_date"]].assign(pt=t, _r=np.arange(len(q))) for t in CLASSES], ignore_index=True)  # 공마다 구종 9개
    mean = {}
    for nm, hl in (("recent", hl_recent), ("long", hl_long)):
        S, N = lookup(prior_table(ok, ["pitcher_id", "pt"], cols, hl, cache=False), qq, ["pitcher_id", "pt"], cols)  # ok는 매번 새 객체
        with np.errstate(invalid="ignore", divide="ignore"):
            mean[nm] = np.where(N > 0, S / N, np.nan)
    d = pd.DataFrame(mean["recent"] - mean["long"], columns=cols)
    d["pt"], d["_r"] = qq["pt"].to_numpy(), qq["_r"].to_numpy()
    w = d.pivot(index="_r", columns="pt", values=cols)  # (len(q), 항목 × 구종)
    w.columns = [f"rec_{a}_{b}" for a, b in w.columns]
    w = w.reindex(columns=[f"rec_{a}_{b}" for a in cols for b in CLASSES])
    w.index = q.index
    return w


# ---------------------------------------------------------------- 3단계 변수 (위치 보정 입력, 투수 분석 model_14부터)
def batter_location_features(m, q, k=50.0):
    """타자 성향 (위치용, 투수 분석 model_14부터): 그 타자의 전날까지 모든 카운트 공 (41명 투수 공만) -> q 순서의 DataFrame
      bat_chase   존 밖(C) 공 스윙률 / bat_zswing  존 안(H·S) 공 스윙률 -> 그 공 전날까지 리그 값 쪽으로 k구 당김
      bat_xbh     타석당 장타(2루타·3루타·홈런) 비율 -> 리그 쪽으로 k타석 당김
      위치는 트래킹이라 전날까지, 결과도 전날까지로 셈 (리그 기록이 없으면 빈 값)"""
    d = m[["batter_id", "game_date", "game_id", "game_pitch_seq", "zone_group", "pitch_call"]].copy()
    d["swing"] = d["pitch_call"].isin(SWING).astype(float)
    d["_all"] = 1
    qa = q.assign(_all=1)
    out = pd.DataFrame(index=q.index)

    def shrunk(data, col, name):  # 타자별 전날까지 비율을 리그 비율 쪽으로 k만큼
        S, N = lookup(prior_table(data, ["batter_id"], [col], cache=False), q, ["batter_id"], [col])  # data는 매번 새 객체 -> 캐시 X
        Sa, Na = lookup(prior_table(data, ["_all"], [col], cache=False), qa, ["_all"], [col])
        lg = np.where(Na[:, 0] > 0, Sa[:, 0] / np.maximum(Na[:, 0], 1), np.nan)  # 리그 비율: 공마다 그 공의 전날까지
        out[name] = (S[:, 0] + k * lg) / (N[:, 0] + k)

    shrunk(d[d["zone_group"].eq("C")], "swing", "bat_chase")
    shrunk(d[d["zone_group"].isin(["H", "S"])], "swing", "bat_zswing")
    pa = (m.sort_values(KEYS).groupby(["game_id", "pa_id"], sort=False)
          .agg(batter_id=("batter_id", "first"), game_date=("game_date", "first"), game_pitch_seq=("game_pitch_seq", "max"), pa_event=("pa_event", "last"))
          .reset_index())
    pa["xbh"] = pa["pa_event"].isin(["H2", "H3", "HR"]).astype(float)
    pa["_all"] = 1
    shrunk(pa, "xbh", "bat_xbh")
    return out


SB_GRP = {**{h: "안타" for h in ["H1", "HI", "HB"]}, **{h: "장타" for h in ["H2", "H3", "HR"]},
          **{h: "볼넷·사구" for h in ["BB", "IB", "HP"]}, **{h: "삼진" for h in ["KK", "KN", "KW", "KB", "KP"]}}  # 이 타자와 앞 대결 결과 묶음
SB_CATS = ["없음", "안타", "장타", "볼넷·사구", "삼진", "아웃·기타"]


def same_batter_features(m, q):
    """이 타자와 그 경기 앞 대결 (위치용, 투수 분석 model_14부터, 경기 기록만): 같은 경기·같은 투수·같은 타자의 바로 앞 타석 -> q 순서의 DataFrame
      sb_prev_<결과>: 바로 앞 대결 결과 원-핫 (없음 = 오늘 첫 대결, 장타 = 2루타·3루타·홈런)"""
    mm = m[GAME_COLS + RESULT_COLS].sort_values(KEYS)
    pa = (mm.groupby(["game_id", "pitcher_id", "batter_id", "pa_id"], sort=False)
          .agg(pa_event=("pa_event", "last"), p0=("game_pitch_seq", "min")).reset_index().sort_values(["game_id", "p0"]))
    pa["res"] = pa["pa_event"].map(SB_GRP).fillna("아웃·기타")
    pa["sb_prev"] = pa.groupby(["game_id", "pitcher_id", "batter_id"], sort=False)["res"].shift().fillna("없음")  # 바로 앞 대결 (자기 타석 X)
    X = (q[KEYS].merge(mm[KEYS + ["pa_id", "pitcher_id", "batter_id"]], on=KEYS, how="left", validate="one_to_one")
         .merge(pa[["game_id", "pitcher_id", "batter_id", "pa_id", "sb_prev"]], on=["game_id", "pitcher_id", "batter_id", "pa_id"], how="left"))
    X.index = q.index
    return pd.DataFrame({"sb_prev_" + c: X["sb_prev"].eq(c).astype(int) for c in SB_CATS}, index=q.index)


def appearance_features(m, q):
    """그 시즌 몇 번째 등판 (위치용, 투수 분석 model_14부터, 경기 기록): 41명 투수 데이터에 있는 경기 기준, 그 경기 포함 -> app_no"""
    gd = (m.groupby(["pitcher_id", "game_id"], sort=False).agg(game_date=("game_date", "first")).reset_index()
          .sort_values(["game_date", "game_id"]))
    gd["app_no"] = gd.groupby(["pitcher_id", gd["game_date"].dt.year]).cumcount() + 1
    X = q[["pitcher_id", "game_id"]].merge(gd[["pitcher_id", "game_id", "app_no"]], on=["pitcher_id", "game_id"], how="left", validate="many_to_one")
    X.index = q.index
    return X[["app_no"]]


def group_residual_loc(data, P3, keys, q, k=50.0, half_life=None, prefix="loc"):
    """그룹별 전날까지 H/S/C (실제 원-핫 − P3) 합 / (공 수 + k) -> q 순서의 (len(q), 3) DataFrame (위치용, 투수 분석 model_14부터)
    = 그 그룹(포수·구장·투수×상황·리그 전체 등)에서 지금 위치 확률이 H/S/C별로 빗나간 정도 (half_life 주면 최근 가중)
    data: P3와 같은 순서의 초구 (zone_group·keys 열 포함), P3: (len(data), 3) 그 공의 전날까지 정보로 만든 H/S/C 확률, 빈 값 행은 안 셈"""
    R = data[KEYS + keys + ["game_date"]].copy()
    cols = ["r_" + c for c in HSC]
    R[cols] = (data["zone_group"].to_numpy()[:, None] == np.array(HSC)[None, :]).astype(float) - P3  # 잔차 (P3가 빈 값이면 안 셈)
    S, N = lookup(prior_table(R, keys, cols, half_life, cache=False), q, keys, cols)  # R은 매번 새 객체 -> 캐시 X
    return pd.DataFrame(S / (N[:, :1] + k), index=q.index, columns=[f"{prefix}_{c}" for c in HSC])


def as_of(m, row, layer=0):
    """그 공을 던지기 직전에 알 수 있는 데이터만 남긴 m 사본 (미래 정보 검사용)
    - 전날까지 경기: 전부
    - 같은 날 다른 경기(더블헤더)·같은 경기 앞 공: 경기 기록 + 결과 열만 (트래킹은 비움)
      layer=1이면 같은 경기 앞 공의 LAYER1_COLS (구종·H/S/C·높이 3·좌우 3)도 남김 (더블헤더 1차전은 층 1에서도 비움)
    - 그 공 자신: 경기 기록만 (결과·트래킹 비움)
    - 그 뒤 공: 없음"""
    d, gid, no = row["game_date"], row["game_id"], row["game_pitch_seq"]
    past = m["game_date"] < d
    today = m["game_date"].eq(d) & (m["game_id"].ne(gid) | (m["game_pitch_seq"] < no))
    me = m["game_id"].eq(gid) & m["game_pitch_seq"].eq(no)
    t = m[past | today | me].copy()
    track = [c for c in t.columns if c not in GAME_COLS + RESULT_COLS]
    def blank(rows, cols):  # 그 행·열을 빈 값으로 (실수 열은 그대로, 나머지는 object로 바꿔서)
        other = [c for c in cols if not pd.api.types.is_float_dtype(t[c])]
        t[other] = t[other].astype(object)
        t.loc[rows, cols] = np.nan

    today_rows = (t["game_date"] == d).to_numpy()
    blank(today_rows, [c for c in track if c not in LAYER1_COLS])  # 오늘 트래킹 비움 (층 1 열은 아래에서 따로)
    l1 = [c for c in LAYER1_COLS if c in t.columns]
    keep1 = (t["game_id"].eq(gid) & t["game_pitch_seq"].lt(no)).to_numpy() if layer >= 1 else np.zeros(len(t), bool)  # 층 1: 같은 경기 앞 공만 남김
    blank(today_rows & ~keep1, l1)
    blank((t["game_id"].eq(gid) & t["game_pitch_seq"].eq(no)).to_numpy(), RESULT_COLS)  # 그 공의 결과 비움
    return t


def check_no_future(feature_fn, m, q, n=100, seed=0, layer=0, **kw):
    """미래 정보 검사: 공 n개를 뽑아 그 공 직전까지 자른 데이터(as_of, 층 layer)로 변수를 다시 계산 -> 전체 데이터로 계산한 값과 같아야 함
    feature_fn(m, q, **kw) -> q 순서의 DataFrame. 다른 공이 있으면 그 공과 열 목록을 돌려줌 (빈 표 = 통과)"""
    full = feature_fn(m, q, **kw)
    rng = np.random.default_rng(seed)
    first = q.groupby(["game_id", "pitcher_id"]).head(1).index  # 그 경기 첫 타자 (앞 공 없음) 일부 포함
    pick = np.r_[rng.choice(q.index, n - n // 5, replace=False), rng.choice(first, n // 5, replace=False)]
    bad = []
    for i in pick:
        row = q.loc[i]
        t = as_of(m, row, layer)
        qi = q.loc[[i]]
        got = feature_fn(t, qi, **kw).iloc[0]
        exp = full.loc[i]
        diff = [c for c in full.columns if not (pd.isna(exp[c]) and pd.isna(got[c])) and not np.isclose(float(exp[c]), float(got[c]))]
        if diff:
            bad.append({"game_id": row["game_id"], "game_pitch_seq": row["game_pitch_seq"], "다른 열": diff})
    print(f"미래 정보 검사: {len(pick)}개 중 다른 공 {len(bad)}개")
    return pd.DataFrame(bad)


# ---------------------------------------------------------------- 결과 파일
def save_results(model, per_pitch, tables=None):
    """results/<model>/per_pitch.parquet와 요약 표(csv) 저장"""
    miss = [c for c in KEYS + P_TYPE + P_ZONE if c not in per_pitch]
    assert not miss, f"필수 열 없음: {miss[:5]}"
    assert not per_pitch.duplicated(KEYS).any(), "같은 공이 두 번 들어 있음"
    assert np.allclose(per_pitch[P_TYPE].sum(1), 1, atol=1e-6) and np.allclose(per_pitch[P_ZONE].sum(1), 1, atol=1e-6), "확률 합이 1이 아님"
    d = os.path.join(RESULTS_DIR, model)
    os.makedirs(d, exist_ok=True)
    per_pitch.to_parquet(os.path.join(d, "per_pitch.parquet"), index=False)
    for name, t in (tables or {}).items():
        t.to_csv(os.path.join(d, name + ".csv"), encoding="utf-8-sig")
    print("저장:", d, sorted(os.listdir(d)))


def load_results(models=None):
    """results/*/per_pitch.parquet 전부 (베이스라인 먼저)"""
    paths = sorted(glob.glob(os.path.join(RESULTS_DIR, "*", "per_pitch.parquet")))
    out = {os.path.basename(os.path.dirname(p)): p for p in paths}
    names = sorted(out, key=lambda s: (s != "baseline", s))
    return {n: pd.read_parquet(out[n]) for n in names if models is None or n in models}


def align(pp, fp, year=TEST_YEAR):
    """그 해 초구 전부(fp 순서)에 공별 예측 붙이기 -> 실제값과 예측이 한 행에"""
    q = fp[fp["season"].eq(year)].reset_index(drop=True)
    pred = pp[[c for c in pp if c in KEYS or c not in q.columns]]
    d = q.merge(pred, on=KEYS, how="left", validate="one_to_one")
    assert d[P_TYPE[0]].notna().all(), f"{year} 초구 중 예측 없는 공 {d[P_TYPE[0]].isna().sum()}개"
    return d


def evaluate(pp, fp, year=TEST_YEAR):
    """한 모델의 주요 지표 (없는 선택 열은 건너뜀)"""
    d = align(pp, fp, year)
    yt, yz = d["pitch_type"].map(TYPE_IDX).to_numpy(), d["zone"].map(ZONE_IDX).to_numpy()
    Pt, Pz = d[P_TYPE].to_numpy(), d[P_ZONE].to_numpy()
    t, z = prob_metrics(Pt, yt), zone_metrics(Pz, yz)
    r = {"구종 logloss": t["logloss"], "구종 top1": t["top1"], "구종 top2": t["top2"], "구종 top3": t["top3"],
         "구종 macro F1": class_report(yt, Pt.argmax(1), CLASSES)[1]["macro F1"],
         "24칸 logloss (실전)": z["logloss"], "24칸 top1": z["top1"], "24칸 top3": z["top3"],
         "H/S/C logloss": z["H/S/C logloss"], "H/S/C 정확도": z["H/S/C 정확도"]}
    if "ll_zone_true" in d:
        r["24칸 logloss (실제 구종)"] = d["ll_zone_true"].mean()
    if "ll_joint" in d:
        r["구종×칸 logloss"] = d["ll_joint"].mean()
    if "dist" in d:
        r["좌표 평균거리 cm"] = d["dist"].mean()
    if "nll_coord" in d:
        r["좌표 NLL"] = d["nll_coord"].mean()
    return r


SCORE_COLS = ["ll_type", "ll_zone", "ll_hsc", "ll_joint", "nll_coord", "dist"]  # 공별 점수 (작을수록 좋음)
# ll_hsc (추가): 24칸 확률을 H/S/C로 합친 실전 log loss -> 채택 조건 (다): 24칸으로 고르고 H/S/C가 나빠지지 않아야 함


def pitch_scores(pp, fp, year=TEST_YEAR):
    """공별 점수 (부트스트랩용): 구종·24칸·H/S/C log loss는 확률에서 계산, 나머지는 있으면 그대로"""
    d = align(pp, fp, year)
    i = np.arange(len(d))
    nll = lambda p: -np.log(np.clip(p, 1e-12, None))
    yz = d["zone"].map(ZONE_IDX).to_numpy()
    s = pd.DataFrame({"game_id": d["game_id"],
                      "ll_type": nll(d[P_TYPE].to_numpy()[i, d["pitch_type"].map(TYPE_IDX).to_numpy()]),
                      "ll_zone": nll(d[P_ZONE].to_numpy()[i, yz]),
                      "ll_hsc": nll((d[P_ZONE].to_numpy() @ GROUP2)[i, pd.Series(ZONE_GROUP[yz]).map({"H": 0, "S": 1, "C": 2}).to_numpy()])})
    for c in SCORE_COLS[3:]:
        if c in d:
            s[c] = d[c].to_numpy()
    return s


def bootstrap_diff(sa, sb, B=1000, seed=0):
    """경기 단위 부트스트랩: 모델 b − 모델 a 공별 점수 평균 차이와 95% 구간 (음수 = b가 좋음)"""
    cols = [c for c in SCORE_COLS if c in sa and c in sb]
    ga, gb = sa.groupby("game_id")[cols].sum(), sb.groupby("game_id")[cols].sum()
    n = sa.groupby("game_id").size()
    D, n = (gb - ga).loc[n.index].to_numpy(), n.to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(n), (B, len(n)))  # 경기를 중복 허용해 다시 뽑기
    boot = D[idx].sum(1) / n[idx].sum(1)[:, None]
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    res = pd.DataFrame({"차이 (b−a)": D.sum(0) / n.sum(), "95% 하한": lo, "95% 상한": hi}, index=cols)
    res["판정"] = np.select([res["95% 상한"] < 0, res["95% 하한"] > 0], ["좋아짐", "나빠짐"], "차이 불확실")
    return res


def group_scores(pp, fp, base=None, year=TEST_YEAR):  # 묶음별·포수별 점수 (진단용, README 3장: 채택은 전체 점수로)
    # pp: 모델 per_pitch, fp: first_pitches 결과 (묶음 열 포함), base: 비교할 모델 per_pitch (주면 차이 = 모델 − base, 음수 = 좋아짐)
    # -> (묶음 표, 포수 표): 공 수, ll_type·ll_zone·ll_hsc 평균 (base가 있으면 차이도)
    s = pitch_scores(pp, fp, year)
    d = align(pp, fp, year)
    s["grp"], s["catcher"] = d["grp"].to_numpy(), d["catcher_nm"].to_numpy()
    cols = ["ll_type", "ll_zone", "ll_hsc"]
    if base is not None:
        sb = pitch_scores(base, fp, year)
        for c in cols:
            s["d_" + c] = s[c].to_numpy() - sb[c].to_numpy()
        cols = cols + ["d_" + c for c in cols]
    out = []
    for key in ["grp", "catcher"]:
        t = s.groupby(key)[cols].mean()
        t.insert(0, "초구", s.groupby(key).size())
        t.insert(1, "비율", t["초구"] / len(s))
        out.append(t.reindex(GROUPS) if key == "grp" else t.sort_index())
    return out[0], out[1]
