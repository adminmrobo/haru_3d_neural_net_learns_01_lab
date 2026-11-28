# 조수 하루의 3차원 실험실 · EP.11 — 틀리면서 배우는 주판봇

> 메일 660통을 (링크, 글자 수, 느낌표) 공간에 찍고, 스팸을 가르다 틀리기만 하던 주판봇이 **곱하고 · 틀린 만큼 재고 · 눈금을 맞추며** 배워 가는 과정을 봅니다.
> 원작: 안상선, 「신경망은 틀리면서 배운다」 인터랙티브 해설 6편 ([원작 페이지](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)) — 같은 가상 메일로 핵심 1~4편을 하루 버전으로 다시 계산했습니다.

- 페이지: `index.html` (GitHub Pages, 한 파일)
- 진행: 조수 하루 · 주판봇(배우는 메일 분류 로봇, 칭찬받으면 화면이 초록) · 초파리 연구원(의심 담당) · 박사(힌트)
- 질문: **틀리기만 하던 주판봇이, 틀린 메일만 보고 스팸 가르기를 배울 수 있을까?**
- 2층 실험대: (22, 0, 10) · 전용 홀로그램 `perceptron`

## 핵심 숫자 (처음 보는 메일 기준)

| 핵심 숫자 | 화면 값 | 재현 코드 원래 값 |
|---|---|---|
| 쉬운 메일(업무 vs 광고 스팸) · 퍼셉트론 | **1.000** | 1.0 (14번 고침, 3바퀴, 기준선 0.714, 시험 105통) |
| 어려운 메일(뉴스레터 vs 피싱) · 바닥 두 축 → 세 축 + 표준화 | **0.683 → 0.983** | 0.683 → 0.983 (기준선 0.667, 시험 60통) |
| 보폭 1 · 200걸음 뒤 비용 · 원래 숫자 → 표준화 | **9.210 → 0.136** | 9.21 → 0.136 |

그 밖의 값: 어려운 메일 바닥 두 축 퍼셉트론 0.667(100바퀴째 72통 틀림) · 원래 숫자 보폭 0.000001 비용 0.476·시험 0.667 · 표준화 보폭 0.000001 비용 0.693·시험 0.967 · 비용 그릇(b = 0) 출발 2.209 → 보폭 0.5 60걸음 0.068 / 보폭 0.05 0.489 · XOR 꺾임 없음 3/4, ReLU 두 개 4/4

## 데이터

`data/mails.csv` — 원작의 **가상 메일 660통** (numpy seed 0, 실제 메일이 아님). 나누기는 CSV의 `split` 열(메일 종류별 4분의 1을 시험으로)을 그대로 씁니다.

| 종류 | 정답 | 통 | 세트 |
|---|---|---|---|
| 업무 메일 | 정상 | 300 | 쉬운 |
| 광고 스팸 | 스팸 | 120 | 쉬운 |
| 뉴스레터 | 정상 | 160 | 어려운 |
| 피싱 스팸 | 스팸 | 80 | 어려운 |

화면 좌표: x = 링크 수(0~12), y(위) = 글자 수 ÷ 700, z = 느낌표 수(0~12).

## 파트 (0번 만화 + 10개, 대사 40개)

| # | 파트 | 장면 |
|---|---|---|
| 0 | 만화로 보는 상황 | 만화 4장 → 봉투가 점이 되며 좌표 격자가 자라남 |
| 1 | 인트로: 틀리면서 배운 결과부터 | **3D** 메일 660통 점구름, 판정면, 핵심 숫자 |
| 2 | 곱하고, 더하고, 틀리면 고친다 (퍼셉트론) | **3D** 바닥 평면의 판정 벽이 틀린 메일마다 돌아감(14번) |
| 3 | 선 하나로 안 될 때 | **3D** 바닥에서 뒤엉킨 어려운 메일, 바퀴마다 틀린 수 |
| 4 | 꺾여야 쌓인다 (활성화 함수) | 시그모이드·ReLU 곡선, XOR 네 경우 |
| 5 | 틀린 정도를 재고 내려간다 (비용 · 경사하강) | **3D** 비용 그릇 위를 구르는 공, 보폭 0.5 / 0.05 |
| 6 | 세 번째 축과 눈금 맞추기 (정규화) | **3D** 글자 수 높이로 들어 올린 메일, 원래 숫자 vs 표준화 비용, 판정면 |
| 7 | 잘 배웠나? | 처음 보는 메일로 맞힌 비율 막대 |
| 8 | 연표 | **3D** 막대 연표 |
| 9 | 코드와 결과 | 결과 표, 코드 줄 강조 |
| 10 | 정리와 대가 | **3D** 점구름과 판정면으로 돌아옴 |

끝 이벤트: 픽셀 색종이, 결과 카드 6장, 하루·주판봇·초파리가 차례로 인사(주판봇 화면은 초록).

## 폴더

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (지금은 캐릭터 팩으로 만든 임시판 → Genspark 판으로 교체)
images/comic/              만화 4장 (Genspark, 아직 없으면 표지로 대신)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## 다시 만들기

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## 출처

- 원작: 안상선, 「신경망은 틀리면서 배운다」, CC BY-NC 4.0
- 연표: Cauchy 1847 (경사하강) · Rosenblatt 1958 (퍼셉트론) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (역전파) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- 그림: 캐릭터 팩 [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

라이선스: CC BY-NC 4.0 — 안상선, 「조수 하루의 3차원 실험실 EP.11 틀리면서 배우는 주판봇」
