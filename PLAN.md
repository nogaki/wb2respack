# wb2respack 設計・実装計画書（v3: astra + opus レビュー反映済み最終案）

## 1. 目的とスコープ

### 目的
`wan2respack` を参考にしつつ、**WannierBerri 26.12** で構築した **SAWF（Symmetry-Adapted Wannier Functions、frozen window 併用）** を **RESPACK**（`calc_chiqw`, `calc_w3d`, `calc_j3d` 等）へ接続する Pure Python CLI アプリケーション `wb2respack` を構築する。

### スコープ（確定要件）
- **DFT バックエンド**: Quantum ESPRESSO (QE) のみ（Norm-Conserving 擬ポテンシャル、`wfc*.dat` 形式、Γ専用圧縮形式は対象外）
- **スピン**: `spin=0`（非磁性・スピン縮退系）のみ
- **k メッシュ**: Γ-centered の完全な一様メッシュ（`nkb1 * nkb2 * nkb3 == NTK` および全格子点の一意性を必須検証）
- **UI**: TOML 設定ファイル + CLI サブコマンド統一（`wb2respack pp|wannierise|convert conf.toml`）
- **実装言語・環境**: Pure Python（`numpy`, `scipy`, `wannierberri`, `irrep`, stdlib `tomllib`）、Fortran ビルドなし。リポジトリ直下の `.venv`（Python 3.12）で実行。

### 非目標（Non-goals）
- スピン分極（`spin=1,2`）および SOC（`ncomp=2`、RESPACK 非対応）
- QE 以外の DFT コード、HDF5 `wfc*.hdf5`、Γ専用 `wfc`
- IBZ 単発 `nscf` からの直接ワニエ化（`irreducible=True`）
- 来歴メタデータのない外部 `chk.npz` の変換（v1 では拒否）
- 可視化専用補助ファイル（`dat.frmsf`, `dat.dos.*`, `dat.iband*`, `orb*` 等）

---

## 2. 一次ソースおよび実機確認で確定済みの規約

### 2.1 RESPACK 出力規約（`/home/nogaki/local/src/RESPACK-20240804-dist/src`）
`./dir-wan/` の **5 ファイル** ＋ `./dir-model/` の **2 ファイル** を出力する：

1. **`dir-wan/dat.ns-nb`**（`chiqw.F:885`, `m_rd_dat_wan.f90:26`）
   - `NTK` 行。v1 は縮退部分空間の分断を避けるため全 k 点で `Ns(ik) = 0, Nb(ik) = NTB`（`ponytail:` 大規模系で圧縮が必要になった時点で縮退ブロック単位切り出しを追加）。
2. **`dir-wan/dat.umat`**（`chiqw.F:898`, `m_rd_dat_wan.f90:48`）
   - 1 行目: `NWF`
   - 以降 `ik = 1..NTK`, `ib = 1..NTB` の順で各行 `NWF` 個の Fortran 複素数 `f"({z.real!r},{z.imag!r})"`（`nan`/`inf` は事前拒否）。
   - `UNT(ib, iw, ik) = Σ_{ig=1..NG0(ik)} C0^*(ig, ib, ik) * W(ig, iw, ik)`。
3. **`dir-wan/dat.wan`**（`calc_intW.F:347`, `calc_intJ.F:330`, `calc_intW4.F:329`, `m_rd_dat_wan.f90:63`）
   - Fortran sequential unformatted（4-byte レコード長；1 レコード `< 2 GiB` を assert）。
   - レコード 1: `int32` `NWF`
   - レコード `2 .. NTK+1`: 各 `ik` に `((W_R(ig, iw, ik), ig=1..NG0(ik)), iw=1..NWF)`（`complex128`、Fortran 列優先＝NumPy `(NWF, NG0(ik))` の C 連続配列）。
   - 書き込む係数は `dir-wfn` 展開基底 `C0` で射影再構成した `W_R = C0 @ UNT`（射影前に §3.3 の独立ゲートを通過）。
4. **`dir-wan/dat.wan-center`**（`calc_intW.F:376`, `calc_intJ.F:359`）
   - ヘッダ 2 行（`#Wannier center`, `#1:x, 2:y, 3:z (in xyz coord)`）＋ `NWF` 行の Cartesian 座標 `(x, y, z)`（`3F20.10`、**単位 Bohr**；WannierBerri の Å 値を `BOHR_TO_ANG = 0.529177210903` で除算。ユニットセル折り返し不要）。
5. **`dir-wan/dat.h_mat_r`**（`m_rd_dat_wan.f90:100-122`, `wannier.F:2577-2671`）
   - ヘッダ 3 行の後、`ia1 = -Na1..Na1`, `ia2 = -Na2..Na2`, `ia3 = -Na3..Na3`（`Na_i = nkb_i // 2`）について `ia1 ia2 ia3`、固定書式 `(i5,i5,2f20.10)` で `ib jb Re(H_R) Im(H_R)`（**単位 eV**、RESPACK 定数 `AU_EV = 27.21151`）、空行。
   - `H_K(i, j, ik) = Σ_b UNT^*(b, i, ik) * E_dir_wfn(b, ik) * UNT(b, j, ik)`（Hartree 計算後に `AU_EV` 乗算）、`H_R(i, j, R) = (1/NTK) Σ_ik H_K(i, j, ik) exp(-i 2π k·R)`（偶数メッシュ境界の `1/2` 重みはファイルに掛けない）。
6. **`dir-model/zvo_hr.dat` および `dir-model/zvo_geom.dat`**（`wannier.F:2690-2700`, `m_wrt_model.f90`）
   - `calc_w3d`/`calc_j3d` が出力する `zvo_ur.dat`/`zvo_jr.dat` と対になる標準モデル出力（`WEIGHT_R` 適用済みホッピング＋格子座標ワニエ中心）。これにより `calc_w3d`/`calc_j3d` が要求する `dir-model/` も自然に生成される。

### 2.2 RESPACK `dir-wfn` の IBZ -> FBZ 展開規約（完全一致必須）
`wannier.F:410-451,606-628`, `wannier_sub.F:436-669`, `qe2respack.py:444-478` に完全準拠：
- `dat.symmetry`: 9 整数を Fortran 列優先 `reshape((3, 3), order="F")` で `rg(:,:,iop)` に格納。`pg(:,iop)` は `qe2respack.py` が既に `-round(ftau * nnp)` を出力しているため再反転しない。`rginv` は `1e-10` 以内で整数であることを検証し `np.trunc(rginv)` で整数化（Fortran `int(rginv)` 準拠）。可能なら XML の対称操作とも照合する。
- `Ecut_for_psi = max_{ik, ig} |(SKI(:,ik) + KGI(:,ig,ik)) · b|^2 + 1.0e-8`。
- FBZ 列挙順：`ik = 1..Nk_irr` 外側、`iop = 1..Nsymq` 内側。
  - `trs = +1`: `ktmp = rg @ SKI` に `kcheck`（`dlt_BZ = +1e-6`、Fortran の `if` 連鎖を `RW` 上書き挙動含め逐語移植）を適用。既出（`1e-4` 判定）でなければ登録。
  - `trs = -1`: 未折り返しの `rg @ SKI` から再計算し `RWtmp = 0` リセット後に `kcheck_trs`（`dlt_BZ = -1e-6`、逐語移植）を適用。`-ktmp` が既出でなければ `SK0 = -ktmp, trs = -1` として登録。
- `make_KG0`: 探索箱は `|ig_i| <= floor(sqrt(Ecut_for_psi) * |a_i| / (2*pi)) + 1` に絞り（`> 150` なら RESPACK と同じくエラー停止）、C 順 `np.indices`（第 3 添字 `igL3` が最速）で `|(q + G)·b|^2 <= Ecut_for_psi` を列挙。`trs = +1` は `q = SK0`、`trs = -1` は `q = -SK0` で `KGtmp` を列挙し、`KG0 = -KGtmp`（**再ソート禁止**）。
- `make_C0`: `i2 = KGtmp + RWtmp`, `i3 = trunc(rginv) @ i2` で IBZ 側 `KGI` 指数を引き、反転前の `KGtmp` で `pf = exp(-i 2π (KGtmp · pg) / nnp)` を乗算。`trs = -1` のときは最後に `conjg(C0_K)`。
- メモリ節約のため全 FBZ の `C0` を同時保持せず **k 点単位でストリーム展開・射影・書出** する。

### 2.3 WannierBerri 26.12 & `irrep` 規約・単位・依存解決
- **`gpaw` 依存の無改変回避（M9）**: `wb2respack` 側で `irrep` import 前に、`gpaw` が未導入の場合のみ `sys.modules` へ最小の `gpaw.rotation` スタブ（呼ばれたら `ImportError`）を登録する。`.venv` を改変せず再現性を保つ。
- **エネルギー原点・単位の厳密統一（B1/M1）**:
  - `dir-wfn/dat.bandcalc` の 2 行目 `eFermi` は **Hartree**（`qe2respack.py:330-333`, `chiqw.F:95`）。
  - `irrep` の `EF` は **eV**。したがって `ef_ev = eF_Ha * irrep.gvectors.Hartree_eV` を渡す（`energy_origin` はフェルミ準位基準に統一）。
  - 品質ゲートの `H_K` 比較は換算定数差（`27.21151` vs `27.2113862`）を避けるため **Hartree 同士**で行う（WB 側固有値を `irrep.gvectors.Hartree_eV` で Hartree へ戻して比較）。
- **WannierBerri 26.12 API（M5/M8）**:
  - `WannierData` を使用（`Wannier90data` は deprecated）。
  - `BandStructure.from_espresso(prefix=..., IBstart=ib_start - 1, IBend=ib_end, EF=ef_ev)`（`prefix` に `.save` なし、`IBstart` は 0-based、`IBend` は排他的上限）。
  - **バンド余裕の必須検証（M3）**: `irrep` の `symm_matrix` は上端 2 バンドのユニタリ検査を無効化するため、`nbnd_wannier >= ib_end + 8`、`NTB(dir-wfn) >= ib_end`、`outer_max < E(ib_end)`（および `ib_end` 境界が縮退多重項を分断していないこと）を検証する。
  - 射影軌道は設定読込時に `wannierberri.symmetry.orbitals.num_orbitals` で名称検証し、`ProjectionsSet` 構築は `BandStructure` 生成後に `spacegroup` を渡して行う（例: `orbitals = ["t2g"]`、`Projection` へは `";"` 結合文字列渡し）。`IrrepsIncompatibleError` は原因が分かるメッセージに整形する。
  - cwd に古い `<seedname>.nnkp` があると黙って読まれるため事前検出し拒否する（または `bkvec` 明示生成）。
  - `include_TR` は常に `False`（irreps 検査の無効化を防ぐ）。`[wannierberri.wannierise]` テーブルのパラメータは `inspect.signature(wb.wannierise)` で検証して `**kwargs` 渡しする。
  - **厳格収束判定（B5/M5）**: `num_iter <= num_iter_converge + 1` を設定読込時に拒否。`import wannierberri` の**後**に `logging.getLogger("wannierberri")` へメモリ上 `Handler` を追加し、`savechk=False` で実行して当該実行の `"Converged after ... iterations"` を捕捉する（追記モードの `wannierberri.log` には依存しない）。
- **位相・G シフト規約（実機検証済み M1/M2）**:
  - `G_shift = round(k_R - k_W)`（整数残差 `< 1e-5`）、`G_W = G_R + G_shift`（`+` 符号）。
  - QE `evc` と `irrep` `WF` は追加の複素共役なし（誤差 `6.8e-16`）。`W = C_aligned @ V`, `UNT = C0^dagger @ W`, `W_R = C0 @ UNT`。

---

## 3. ワークフローと詳細設計

### 3.1 全体フロー（CLI: `wb2respack pp|wannierise|convert conf.toml`）

```text
[1. ユーザー: QE scf + IBZ nscf (高バンド, diago_full_acc=.true. 推奨)]
        │
        ▼
[2. wb2respack pp conf.toml]
   - 既存 dir-wfn 流用時は qe_nscf_save XML と k 点・固有値を照合。
     未生成なら出力先と同一 FS 上の一時ディレクトリを cwd にして sys.executable で
     qe2respack.py を実行し dir-wfn/ へ原子配置。
   - IBZ nscf XML の electron_control.diago_full_acc を確認（false なら警告）。
   - dir-wfn から RESPACK 同一順の FBZ k 点列 SK0 を生成し Γ-centered 一様性を検証。
   - 別 outdir（wan_outdir）に SCF の charge-density.dat(.hdf5) と data-file-schema.xml をコピーし、
     nscf_wannier.in を生成：
     * nosym=.true., noinv=.true., diago_full_acc=.true.
     * occupations が tetrahedra* なら smearing へ自動置換
     * K_POINTS crystal を %.12f 精度で SK0 出力
     * nbnd >= ib_end + 8 を強制検証
        │
        ▼
[3. ユーザー: pw.x < nscf_wannier.in（低エネルギー少数バンドのみ）]
        │
        ▼
[4. wb2respack wannierise conf.toml]
   - gpaw スタブ登録 -> irrep / wannierberri import -> メモリ上 logging Handler 装着
   - BandStructure.from_espresso(prefix=..., IBstart=ib_start-1, IBend=ib_end, EF=ef_ev)
   - nbnd / ib_end 余裕・縮退境界・outer_max < E(ib_end)・残存 .nnkp を検証
   - WannierData.from_bandstructure(..., projections=..., irreducible=False, ecut_sym=...)
   - wannierise(..., sitesym=True, savechk=False, **wb_kwargs) を実行し収束捕捉
   - 収束（または require_converged=false）後に <seedname>.chk.npz と
     来歴メタデータ <seedname>.wb2respack.json を保存：
     * qe_band_indices (0-based), ib_start, ib_end, num_bands, num_wann
     * ef_ha, ef_ev, hartree_ev_irrep, froz/outer 設定, actual frozen_mask
     * nscf_wannier_prefix, xml_sha256, wfc_stats (filename/size/mtime), eig_ha_sample/hash
     * ecutwfc, lattice_bohr, convergence 統計 (converged, n_iter, spreads, wcc_cart)
        │
        ▼
[5. wb2respack convert conf.toml]
   - wannierberri を import せず（cwd に .log/.out を作らない）、np.load で chk.npz と
     wb2respack.json を読込（メタデータ欠落は拒否）
   - nscf_wannier.save の xml_sha256・wfc_stats・固有値をメタデータと照合（同一 .save 保証）
   - irrep.parsers.espresso.ParserEspresso(prefix) を準備し、dir-wfn/ と格子・ecutwfc 一致を検証
   - 各 FBZ 点 jk = 0..NTK-1 を k 点単位でストリーム処理：
     * IBZ -> FBZ 展開で SK0[jk], KG0[jk], C0[jk] を生成
     * 対応する ik_wb を特定し ParserEspresso.parse_kpoint(ik_wb) で生 WF, 生 Miller 指数,
       実代表点 k_W を直接読込（切り詰めなし・自動正規化なし・assert len(kg) == npw(XML)）
     * G_shift = round(k_R - k_W), G_W = G_R + G_shift で全 G 点一致（欠損 0）を検証し C_aligned 構成
     * W = C_aligned @ V,  UNT = C0^dagger @ W,  W_R = C0 @ UNT
     * §3.2 品質ゲート 5 項目を検査
     * 一時ディレクトリ内の dat.wan / dat.umat / dat.ns-nb へ書出、H_K (Hartree) を蓄積
   - 全 k 点通過後、dat.wan-center (Bohr), dat.h_mat_r (eV), dir-model/zvo_hr.dat, zvo_geom.dat を書出
   - 既存 dir-wan があれば退避の上で原子置換し、診断サマリを表示
        │
        ▼
[6. ユーザー: RESPACK calc_chiqw (flg_cRPA=1) -> calc_w3d / calc_j3d]
```

### 3.2 品質診断ゲート（ハード失敗条件）
全 `jk = 0..NTK-1` について以下を検査し、1 つでも超過すれば出力ディレクトリを差し替えずに非ゼロ終了する：
1. **来歴・格子・カットオフ一致**: `xml_sha256`・`wfc_stats`・固有値一致、格子差 `< 1e-8` Bohr、`ecutwfc` 一致、`len(kg) == npw(XML)`、欠損 G 数 `== 0`。
2. **ワニエ波動関数正規直交性**: `max_k ||W^dagger W - I||_max < tol_w`（既定 `1e-6`）
3. **RESPACK 基底への射影ユニタリ性**: `max_k ||UNT^dagger UNT - I||_max < tol_u`（既定 `1e-4`）
4. **波動関数射影残差（独立指標）**: `max_k ||W - W_R||_F / sqrt(NWF) < tol_proj`（既定 `1e-3`）
5. **ハミルトニアン整合性（Hartree 比較）**: `max_k ||UNT^dagger diag(E_dir_wfn_Ha) UNT - V^dagger diag(E_wb_Ha) V||_max < tol_h_ha`（既定 `3e-6 Ha` ≈ `8e-5 eV`）。

---

## 4. TOML 設定スキーマ（`wb2respack.toml`）

```toml
[base]
qe_nscf_save = "./work_ibz/prefix.save"       # IBZ nscf の QE .save
nscf_wannier_prefix = "./work_wan/prefix"     # FBZ nscf_wannier の prefix（.save なし）
dir_wfn = "./dir-wfn"
dir_wan = "./dir-wan"
dir_model = "./dir-model"
seedname = "wannier"
qe2respack = "/home/nogaki/local/app/respack/respack-20240804/bin/qe2respack.py"

[preproc]
nscf_template = "./nscf.in"
nscf_wannier_in = "./nscf_wannier.in"
wan_outdir = "./work_wan"
nbnd_wannier = 32                             # >= ib_end + 8 を強制検証
smearing = "gaussian"                         # tetrahedra* 置換用
degauss = 0.01                                # Ry

[wannierberri]
ib_start = 1                                  # 1-based inclusive
ib_end = 24                                   # 1-based inclusive
ecut_sym = 100.0
require_converged = true

[wannierberri.wannierise]
# inspect.signature(wb.wannierise) で検証しそのまま **kwargs 渡し（sitesym=true 既定）
sitesym = true
froz_min = -2.0                               # フェルミ準位基準 [eV]
froz_max = 2.0
outer_min = -6.0
outer_max = 6.0
num_iter = 1000
conv_tol = 1e-9
num_iter_converge = 3
mix_ratio_z = 0.5
localise = true

[[wannierberri.projections]]
position_frac = [0.5, 0.5, 0.5]
orbitals = ["t2g"]

[convert]
overlap_unitarity_tol = 1e-4
wfn_orthonorm_tol = 1e-6
projection_residual_tol = 1e-3
hamiltonian_tol_ha = 3e-6
```

---

## 5. モジュール構成（最小・Pure Python）

```text
wb2respack/
├── pyproject.toml            # package + console_script `wb2respack`
├── README.md
├── src/wb2respack/
│   ├── __init__.py           # gpaw 遅延スタブ登録ヘルパ
│   ├── config.py             # tomllib 読込 + 境界バリデーション
│   ├── respack_io.py         # dir-wfn 読込 / IBZ->FBZ 展開 / dir-wan + dir-model 書出
│   ├── qe.py                 # pp 前処理（SCF 引継ぎ、nscf_wannier.in 生成、安全 qe2respack 実行）
│   ├── wb_runner.py          # irrep + WannierData.from_bandstructure + wannierise 収束捕捉 + メタデータ保存
│   ├── convert.py            # ParserEspresso 直接読込、k/G マッチング、W/UNT/W_R/H(R) 構成、品質ゲート
│   └── cli.py                # `wb2respack pp|wannierise|convert conf.toml`
└── tests/
    └── test_wb2respack.py    # 単体テスト群
```

---

## 6. 段階的実装フェーズと受け入れ基準（Acceptance Criteria）

### Phase 0: 依存・JIT 動作確認
- `gpaw` 遅延スタブ方式で `.venv` 無改変のまま `import irrep; import wannierberri`（Numba JIT 有効、`NUMBA_DISABLE_JIT` なし）が正常動作することを検証。
- RESPACK 同梱 NC 擬ポテンシャル（`/home/nogaki/local/src/RESPACK-20240804-dist/sample/quantum-espresso/Si.fcc.6x6x6/PP/Si_ONCV_PBE-1.1.upf` および `SrVO3.sc.6x6x6/PP/{Sr,V,O}_ONCV_PBE-1.0.upf`）の存在を確認。

### Phase 1: コア実装（`config.py`, `respack_io.py`, `convert.py`）
- **AC-1（Fortran 実機互換）**: 書き出した `dir-wan/`（5 ファイル）および `dir-model/`（`zvo_hr.dat`, `zvo_geom.dat`）を gfortran の小リーダー（RESPACK 同一 `read` 文・`(i5,i5,2f20.10)` 書式）で読み戻して数値一致。
- **AC-2（ゲージ共変性・`G_shift` 折り返し・異常拒否）**: 合成データで `C -> C Q, V -> Q^dagger V` および `k_R - k_W = G_shift != 0` に対し `W_R, H_K, H(R)` が `< 1e-12` で不変。誤った `.save`・欠損 G・`len(kg) != npw`・`nan/inf` を確実に拒否。

### Phase 2: WannierBerri SAWF 連携・前処理・CLI（`wb_runner.py`, `qe.py`, `cli.py`）
- **AC-3（前処理安全性）**: `wb2respack pp` が元 `.save`・既存 `dir-wfn` を破壊せず、`diago_full_acc=.true.`・`nosym=.true.`・`noinv=.true.`・`tetrahedra*` 置換・`%.12f` の `K_POINTS crystal` を出力。
- **AC-4（厳格収束判定）**: `num_iter=5, num_iter_converge=3` 等で未収束時に `require_converged=true` で必ず非ゼロ終了し `chk.npz` を保存しない。`num_iter <= num_iter_converge + 1` は設定読込時に拒否。

### Phase 3: 実機 E2E 検証（QE 7.5 + RESPACK 20240804）
空の作業ディレクトリで RESPACK 同梱 NC 擬ポテンシャルを使い **3 ケース** を実機完走させる：
1. **Si（4x4x4、非共型対称性 + 孤立価電子帯 SAWF）**
2. **Td-Si（2 原子を別種 `Si1`/`Si2` + 同一 UPF で反転対称を破り、`trs=-1`・`kcheck_trs`・`KG0=-KGtmp`・`conjg` 経路を実測）＋ `[0,1)` 折り返し k リストで `G_shift != 0` 実測**
3. **SrVO3（4x4x4、`t2g` 縮退 + disentanglement + frozen window SAWF + cRPA）**

検証項目：
- Si / Td-Si で `||UNT^dagger UNT - I||_max < 1e-6`（G 順序・位相・TRS 共役の完全証明）
- 全系で `wb2respack pp` -> QE -> `wannierise` -> `convert` -> `calc_chiqw`（`flg_cRPA=1`）-> `calc_w3d` -> `calc_j3d` 完走
- ログ中の `PROBABILITY MATRIX`（各 k 点 total ≈ `NWF`）、全 q 点完了（既計算スキップなし）、`dir-intW/dat.Wmat`、`dir-intJ/dat.Jmat`、`dir-model/zvo_{hr,geom,ur,jr}.dat` の有限値出力を確認
- 別ディレクトリ（`dir-wfn` をシンボリックリンク共有）で実行した RESPACK 組み込み `calc_wannier` と比較し、孤立バンド（Si）では射影子・補間固有値一致、SrVO3 `t2g` では補間バンドおよび遮蔽クーロン相互作用 `U, J` が ±3% 以内で一致することを確認。
