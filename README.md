# semisim — 고단차 패터닝 & 패키징 열·기계 시뮬레이션 툴킷 (v0.1)

포토 소재와 패키징 소재의 **배합(formulation) 변수 → 공정 결과**를 물리 기반으로 연결하는 Python 툴킷입니다.
결과의 절대값보다는 경향과 메커니즘을 이해하는 데 맞춰 설계했습니다. 정량 예측에 쓰려면 먼저 실측 데이터로 보정(calibration)해야 합니다.

## 설치
```bash
pip install numpy scipy matplotlib scikit-image scikit-fem scikit-fmm xraydb pytest
python -m pytest -q tests/          # 물리 검증 5개
jupyter lab notebooks/
```
결과 그림은 `out/` 폴더에도 저장됩니다.

## 노트북 (물리 설명 + 실행 결과 포함)
| 노트북 | 내용 | 실행 시간 (2코어) |
|---|---|---|
| `01_optics_and_EUV_topography.ipynb` | 회절·레일리 해상도, Abbe 결상과 조명(conventional vs dipole), 막 내부 흡수·정재파, 평탄화(DOP), 15 nm 단차 위 EUV CAR/MOR | 약 1분 |
| `02_packaging_RDL_iline.ipynb` | Dill ABC 표백, 고반사 Cu 위 swing curve, 3 µm Cu 단차 위 2/2 µm RDL의 노광량 공정창 | 약 30초 |
| `03_resist_formulation_stochastics.ipynb` | 조성 → EUV 흡수(xraydb), 광자 세기, CAR/MOR 화학 방정식, stochastic cliff, PAG·quencher 배합 → RLS 평면 | 약 5분 |
| `04_package_thermomechanics.ipynb` | 열탄성 FEM 지배 방정식, Timoshenko 검증, Mori-Tanaka/Kerner/Lewis-Nielsen 복합재, EMC·underfill 배합 → 휨·응력, 다이 발열 | 약 15초 |

라이브러리 본체(`semisim/*.py`)는 노트북에서 import해 쓰는 모듈이라 `.py`로 유지했습니다.

## 구조
| 모듈 | 역할 | 주요 라이브러리 |
|---|---|---|
| `topography.py` | 단차·트렌치 기판, 스핀코팅 평탄화 모델 (DOP) | scipy.ndimage |
| `materials.py` | 광학상수 n+ik (EUV는 조성에서 계산), 패키지 재료 DB | **xraydb** |
| `optics.py` | 부분 결맞음 Abbe 결상 + 디포커스, 박막 정재파·swing curve | numpy.fft |
| `resist.py` | 광자 shot noise, PAG/quencher/클러스터 무질서, 2차전자 blur, PEB 반응-확산, Dill 표백, Mack 현상 | scipy, **scikit-fmm** |
| `metrics.py` | CD, LER/LWR(3σ), PSD, bridge/break 확률 | numpy |
| `pipeline.py` | 위 단계를 묶은 `PatterningConfig` → `run()` | |
| `formulation.py` | 레지스트 레시피 → 모델 파라미터; 필러 충전 고분자 (Mori-Tanaka, Kerner/Turner, Lewis-Nielsen) | xraydb |
| `thermomech.py` | 2D plane-strain FEM: 열전도 + 열탄성 (Tg 전후 α1/α2), warpage·응력 | **scikit-fem** |
| `viz.py` | 단면·평면도·응력맵 플롯 | matplotlib |

## 최소 사용 예
```python
from semisim import pipeline as P, resist as R, formulation as fm

model = fm.example_car(pag_wt=0.10, quencher_mol_ratio=0.25).to_model(R.preset("EUV-CAR"))
cfg = P.PatterningConfig(resist=model, dose=55, topo="step", topo_height=15,
                         planarization_length=80, length_y=256)
r = P.run(cfg)
print(r["cd"], r["ler3s"], r["p_break"], r["p_bridge"])
```
```python
from semisim import thermomech as tm, formulation as fm
uf = tm.MaterialProps(**fm.filled_polymer_props(wt=0.6))      # 60 wt% silica underfill
res = tm.solve(tm.flip_chip_package(mats={"bump_layer": uf}), T_ref=150, T_uniform=25)
print(tm.warpage_um(res))
```

## 검증 (tests/)
- 빈 마스크(open frame) 강도 = 1
- 결맞음 3-빔 결상 = 해석해 |½ − (2/π)cos|²
- swing curve 주기 = λ/2n
- Si/Cu 이중층 곡률: FEM vs Timoshenko 해석해, 오차 0.6%
- 복합재 모델의 극한값 (필러 0 wt%이면 매트릭스 물성, 그 외에는 두 상 물성 사이)

## 알려진 한계
스칼라 광학, thin-mask 근사(EUV mask-3D 효과 없음), 토포그래피 측벽 산란 무시, 선형탄성(점탄성·cure 수축·크리프 없음), 2D plane strain, 응력 특이점 근방 값의 메시 의존성.
기본 파라미터는 대표값이므로 실측으로 보정해야 합니다. 자세한 내용은 해석 가이드 PDF에 정리했습니다.
