**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

# 조수 하루의 3차원 실험실 · EP.11 — 틀리면서 배우는 주판봇

> 메일 660통을 (링크, 글자 수, 느낌표) 공간에 찍고, 스팸을 가르다 틀리기만 하던 주판봇이 **곱하고 · 틀린 만큼 재고 · 눈금을 맞추며** 배워 가는 과정을 봅니다.
> 원작: 안상선, 「신경망은 틀리면서 배운다」 인터랙티브 해설 6편 ([원작 페이지](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)) — 같은 가상 메일로 핵심 1~4편을 하루 버전으로 다시 계산했습니다.

- 페이지: `index.html` (GitHub Pages, 한 파일)
- 진행: 조수 하루 · 주판봇(배우는 메일 분류 로봇, 칭찬받으면 화면이 초록) · 초파리 연구원(의심 담당) · 박사(힌트)
- 질문: **틀리기만 하던 주판봇이, 틀린 메일만 보고 스팸 가르기를 배울 수 있을까?**
- 2층 실험대: (22, 0, 10) · 전용 홀로그램 `perceptron`

## 언어

이 시리즈는 한국어 원본과 외국어판 6개로 볼 수 있다.

- 고르는 방법: 화면 최상단 메뉴의 🌐 언어 선택 상자나 오른쪽 아래 🌐 배너에서 고른다. 고른 언어는 브라우저에 기억된다.
- 자동 전환: 한국어 페이지에 처음 들어오면, 브라우저 언어가 지원 언어일 때 그 언어판으로 옮겨 간다. 번역판 주소로 들어오면 그대로 연다.
- 주소 끝에 `?lang=en`처럼 붙이면 그 언어로 바로 연다.
- 언어판 파일은 `이름.언어코드.html` 꼴이다.

<!-- i18n:langtable -->
| 언어 | 파일 이름 | 바로 보기 |
|---|---|---|
| 한국어 | `index.html` | [바로 보기](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [바로 보기](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [바로 보기](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [바로 보기](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [바로 보기](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [바로 보기](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [바로 보기](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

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
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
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

---

<a id="en"></a>

# Assistant Haru's 3D Lab · EP.11 — AbaBot Learns by Getting It Wrong

> Plot 660 emails in a (links, character count, exclamation marks) space, and watch AbaBot, who kept getting spam wrong, learn by **multiplying, measuring its mistakes, and calibrating its scales**.
> Original: Ahn Sangsun, "Neural Nets Learn by Getting It Wrong" interactive commentary Part 6 ([original page](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)). Core Parts 1–4 are recomputed in the Haru version on the same fictional emails.

- Page: `index.html` (GitHub Pages, a single file)
- Cast: Assistant Haru · AbaBot (the mail-sorting robot that learns; its screen turns green when praised) · Fruit Fly Researcher (the skeptic) · Doctor (hints)
- Question: **Can AbaBot, who only got things wrong, learn to sort spam from the mails it got wrong?**
- Second-floor lab bench: (22, 0, 10) · dedicated hologram `perceptron`

## Language

This series is available in the original Korean and six foreign-language editions.

- To choose: use the 🌐 language selector in the top menu, or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Automatic switch: on first visiting the Korean page, if the browser language is supported, you're moved to that language edition. Opening a translated address opens it as is.
- Append `?lang=en` (or similar) to the address to open it in that language right away.
- Language edition files are named `name.languagecode.html`.

<!-- i18n:langtable -->
| Language | File name | View |
|---|---|---|
| 한국어 | `index.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Key numbers (on unseen emails)

| Key number | On-screen value | Original value in reproduction code |
|---|---|---|
| Easy emails (work vs ad spam) · perceptron | **1.000** | 1.0 (14 fixes, 3 rounds, baseline 0.714, test 105 mails) |
| Hard emails (newsletter vs phishing) · two floor axes → three axes + standardization | **0.683 → 0.983** | 0.683 → 0.983 (baseline 0.667, test 60 mails) |
| Step size 1 · cost after 200 steps · raw numbers → standardized | **9.210 → 0.136** | 9.21 → 0.136 |

Other values: hard emails, two-floor-axis perceptron 0.667 (72 mails wrong at round 100) · raw numbers, step size 0.000001, cost 0.476, test 0.667 · standardized, step size 0.000001, cost 0.693, test 0.967 · cost bowl (b = 0) start 2.209 → step size 0.5, 60 steps 0.068 / step size 0.05 0.489 · XOR without bend 3/4, two ReLUs 4/4

## Data

`data/mails.csv` — the **fictional 660 emails** from the original (numpy seed 0, not real emails). For the split, we use the `split` column in the CSV as is (a quarter of each mail type goes to the test set).

| Type | Label | mails | Set |
|---|---|---|---|
| Work email | Normal | 300 | Easy |
| Ad spam | Spam | 120 | Easy |
| Newsletter | Normal | 160 | Hard |
| Phishing spam | Spam | 80 | Hard |

Screen coordinates: x = link count (0–12), y (up) = character count ÷ 700, z = exclamation mark count (0–12).

## Parts (comic 0 + 10, 40 lines)

| # | Part | Scene |
|---|---|---|
| 0 | The situation in comic form | Four comic panels → envelopes become points and the coordinate grid grows |
| 1 | Intro: the results first, learned by getting it wrong | **3D** point cloud of 660 emails, decision plane, key numbers |
| 2 | Multiply, add, and fix mistakes (perceptron) | **3D** the decision wall on the floor plane turns with each wrong mail (14 times) |
| 3 | When one line isn't enough | **3D** hard emails tangled on the floor, wrong count per round |
| 4 | It has to bend to stack up (activation function) | Sigmoid and ReLU curves, the four XOR cases |
| 5 | Measure how wrong you are and go downhill (cost · gradient descent) | **3D** a ball rolling over the cost bowl, step sizes 0.5 / 0.05 |
| 6 | Calibrating the third axis and the scales (regularization) | **3D** emails lifted by character count, raw vs standardized cost, decision plane |
| 7 | Did it really learn? | Bar chart of the share correct on unseen emails |
| 8 | Timeline | **3D** bar timeline |
| 9 | Code and results | Results table, code lines highlighted |
| 10 | Summary and the price | **3D** back to the point cloud and decision plane |

Ending event: pixel confetti, six result cards, and Haru, AbaBot, and the Fruit Fly Researcher greet you in turn (AbaBot's screen is green).

## Folder

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Rebuild

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Sources

- Original: Ahn Sangsun, "Neural Nets Learn by Getting It Wrong," CC BY-NC 4.0
- Timeline: Cauchy 1847 (gradient descent) · Rosenblatt 1958 (perceptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (backpropagation) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Art: character pack [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

License: CC BY-NC 4.0 — Ahn Sangsun, "Haru's 3D Lab EP.11 AbaBot Learns by Getting It Wrong"

---

<a id="zh"></a>

# 助手哈鲁的三维实验室 · EP.11 — 边错边学的算盘宝

> 把 660 封邮件标到（链接、字数、感叹号）空间里，看只会判错的算盘宝如何 **相乘 · 计算误差 · 对齐刻度** 地学习。
> 原作：安尚善，《神经网络边错边学》交互解读第6篇（[原作页面](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)）——用同样的模拟邮件，把核心的第1~4篇按哈鲁版本重新计算。

- 页面：`index.html`（GitHub Pages，单文件）
- 角色：助手哈鲁 · 算盘宝（学习邮件分类的机器人，获得表扬时屏幕变绿）· 果蝇研究员（负责质疑）· 博士（提示）
- 问题：**只会判错的算盘宝，能否只靠判错的邮件学会分拣垃圾邮件？**
- 二层实验台：(22, 0, 10) · 专用全息 `perceptron`

## 语言

本系列有韩文原版和 6 个外语版本可以阅读。

- 选择方法：在页面顶部菜单的 🌐 语言选择框或右下角的 🌐 横幅中选择。所选语言会保存在浏览器中。
- 自动切换：首次进入韩文页面时，如果浏览器语言是支持的语言，会自动切换到对应语言版。通过译本地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，可直接以该语言打开。
- 语言版文件名为 `名称.语言代码.html`。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接查看 |
|---|---|---|
| 한국어 | `index.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 核心数字（以未见过的邮件为准）

| 核心数字 | 页面数值 | 复现代码原始值 |
|---|---|---|
| 简单邮件（业务 vs 广告垃圾）· 感知机 | **1.000** | 1.0（修正 14 次，3 轮，基准线 0.714，测试 105 封） |
| 难邮件（新闻 vs 钓鱼）· 地面两条轴 → 三条轴 + 标准化 | **0.683 → 0.983** | 0.683 → 0.983（基准线 0.667，测试 60 封） |
| 步长 1 · 200 步后的损失 · 原始数字 → 标准化 | **9.210 → 0.136** | 9.21 → 0.136 |

其他数值：难邮件地面两条轴感知机 0.667（第100轮判错 72 封）· 原始数字步长 0.000001 损失 0.476 · 测试 0.667 · 标准化步长 0.000001 损失 0.693 · 测试 0.967 · 损失碗（b = 0）起点 2.209 → 步长 0.5 走 60 步 0.068 / 步长 0.05 0.489 · XOR 无弯折 3/4，两个 ReLU 4/4

## 数据

`data/mails.csv` —— 原作的 **模拟邮件 660 封**（numpy seed 0，并非真实邮件）。划分直接使用 CSV 中的 `split` 列（每类邮件的四分之一作为测试）。

| 类别 | 标签 | 封 | 数据集 |
|---|---|---|---|
| 业务邮件 | 正常 | 300 | 简单 |
| 广告垃圾邮件 | 垃圾 | 120 | 简单 |
| 新闻邮件 | 正常 | 160 | 难 |
| 钓鱼垃圾邮件 | 垃圾 | 80 | 难 |

画面坐标：x = 链接数（0~12），y（上）= 字数 ÷ 700，z = 感叹号数（0~12）。

## 章节（第0张漫画 + 10 个，台词 40 句）

| # | 章节 | 场景 |
|---|---|---|
| 0 | 漫画看情境 | 漫画 4 张 → 信封变成点，坐标网格生长 |
| 1 | 开场：先看边错边学的结果 | **3D** 660 封邮件点云、判定面、核心数字 |
| 2 | 相乘、相加，判错就修正（感知机） | **3D** 地面上的判定墙随判错的邮件转动（第14次） |
| 3 | 一条线不够的时候 | **3D** 地面上缠在一起的难邮件，每轮判错的数量 |
| 4 | 要弯折才能叠加（激活函数） | Sigmoid · ReLU 曲线，XOR 四种情况 |
| 5 | 衡量错得多少，然后向下走（损失 · 梯度下降） | **3D** 在损失碗上滚动的小球，步长 0.5 / 0.05 |
| 6 | 第三条轴和刻度对齐（正则化） | **3D** 按字数抬起的邮件，原始数字与标准化的损失对比，判定面 |
| 7 | 真的学会了吗？ | 用未见过的邮件测得的正确率条形图 |
| 8 | 年表 | **3D** 柱状年表 |
| 9 | 代码与结果 | 结果表，代码行高亮 |
| 10 | 总结与代价 | **3D** 回到点云与判定面 |

结束事件：像素彩纸，6 张结果卡片，哈鲁、算盘宝、果蝇依次打招呼（算盘宝的屏幕变绿）。

## 文件夹

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## 重新生成

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## 出处

- 原作：安尚善，《神经网络边错边学》，CC BY-NC 4.0
- 年表：Cauchy 1847（梯度下降）· Rosenblatt 1958（感知机）· Minsky & Papert 1969（Perceptrons）· Rumelhart, Hinton & Williams 1986（反向传播）· Ioffe & Szegedy 2015（Batch Normalization, arXiv:1502.03167）
- 图像：角色包 [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

许可：CC BY-NC 4.0 —— 安尚善，《助手哈鲁的三维实验室 EP.11 边错边学的算盘宝》

---

<a id="ja"></a>

# 助手ハルの3次元実験室 · EP.11 — 間違えながら学ぶアバボット

> メール660通を（リンク数、文字数、感嘆符）の空間に打ち込み、スパムを仕分けては間違えてばかりいたアバボットが、**掛けて・間違えた分だけ測って・目盛りを合わせながら** 学んでいく過程をご覧ください。
> 原作：アン・サンソン「ニューラルネットワークは間違えながら学ぶ」インタラクティブ解説6話（[原作ページ](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)）— 同じ仮想メールでコアの1〜4話をハル版として計算し直しました。

- ページ：`index.html`（GitHub Pages、ファイル1つ）
- 登場人物：助手ハル · アバボット（間違えながら学ぶメール仕分けロボ、褒められると画面が緑）· ショウジョウバエ研究員（疑い担当）· 博士（ヒント）
- 問い：**間違えてばかりのアバボットは、間違えたメールだけを見てスパムの仕分けを学べるのか？**
- 2階の実験台：(22, 0, 10) · 専用ホログラム `perceptron`

## 言語

このシリーズは韓国語の原本と外国語版6種で見ることができます。

- 選び方：画面最上部のメニューにある🌐言語選択ボックス、または右下の🌐バナーから選びます。選んだ言語はブラウザに記憶されます。
- 自動切り替え：韓国語ページに初めて来たとき、ブラウザの言語が対応言語であればその言語版へ移ります。翻訳版のアドレスで開いた場合はそのまま開きます。
- アドレスの末尾に `?lang=en` のように付けると、その言語で直接開きます。
- 言語版ファイルは `名前.言語コード.html` の形式です。

<!-- i18n:langtable -->
| 言語 | ファイル名 | 直接見る |
|---|---|---|
| 한국어 | `index.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 主要な数字（初めて見るメールでの値）

| 主要な数字 | 画面の値 | 再現コードの元の値 |
|---|---|---|
| 簡単なメール（業務 vs 広告スパム）· パーセプトロン | **1.000** | 1.0（14回修正、3周、基準線 0.714、テスト105通） |
| 難しいメール（ニュースレター vs 詐欺）· 二つの軸 → 三つの軸 + 標準化 | **0.683 → 0.983** | 0.683 → 0.983（基準線 0.667、テスト60通） |
| 歩幅1 · 200歩後の損失 · 元の数字 → 標準化 | **9.210 → 0.136** | 9.21 → 0.136 |

その他の値：難しいメール・床の二つの軸パーセプトロン 0.667（100周目に72通を間違え）· 元の数字 歩幅0.000001 損失 0.476・テスト 0.667 · 標準化 歩幅0.000001 損失 0.693・テスト 0.967 · 損失の器（b = 0）出発 2.209 → 歩幅0.5 60歩 0.068 / 歩幅0.05 0.489 · XOR 折れ目なし 3/4、ReLU二つ 4/4

## データ

`data/mails.csv` — 原作の**仮想メール660通**（numpy seed 0、実際のメールではありません）。分割はCSVの `split` 列（メールの種類ごとに4分の1をテストに）をそのまま使います。

| 種類 | 正解 | 通 | セット |
|---|---|---|---|
| 業務メール | 正常 | 300 | 簡単 |
| 広告スパム | スパム | 120 | 簡単 |
| ニュースレター | 正常 | 160 | 難しい |
| 詐欺スパム | スパム | 80 | 難しい |

画面の座標：x = リンク数（0〜12）、y（上）= 文字数 ÷ 700、z = 感嘆符の数（0〜12）。

## パート（0番のまんが + 10個、せりふ40個）

| # | パート | 場面 |
|---|---|---|
| 0 | まんがで見る状況 | まんが4コマ → 封筒が点になり、座標の格子が育つ |
| 1 | 導入：間違えながら学んだ結果から | **3D** メール660通の点群、判定面、主要な数字 |
| 2 | 掛けて、足して、間違えたら直す（パーセプトロン） | **3D** 床の判定壁が間違えたメールごとに回る（14回） |
| 3 | 線一本ではうまくいかないとき | **3D** 床で絡み合った難しいメール、周回ごとの間違いの数 |
| 4 | 折れてこそ積み重なる（活性化関数） | シグモイド・ReLUの曲線、XORの四つの場合 |
| 5 | どれだけ間違えたかを測って降りていく（損失・勾配降下） | **3D** 損失の器の上を転がるボール、歩幅0.5 / 0.05 |
| 6 | 三つ目の軸と目盛り合わせ（正則化） | **3D** 文字数の高さに持ち上げたメール、元の数字 vs 標準化の損失、判定面 |
| 7 | ちゃんと学べたでしょうか？ | 初めて見るメールでの正解率の棒グラフ |
| 8 | 年表 | **3D** 棒の年表 |
| 9 | コードと結果 | 結果の表、コード行のハイライト |
| 10 | まとめと代償 | **3D** 点群と判定面に戻る |

エンディングイベント：ドット絵の紙吹雪、結果カード6枚、ハル・アバボット・ショウジョウバエが順番にあいさつ（アバボットの画面は緑）。

## フォルダ

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## 作り直す

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## 出典

- 原作：アン・サンソン「ニューラルネットワークは間違えながら学ぶ」、CC BY-NC 4.0
- 年表：Cauchy 1847（勾配降下）· Rosenblatt 1958（パーセプトロン）· Minsky & Papert 1969（Perceptrons）· Rumelhart, Hinton & Williams 1986（誤差逆伝播）· Ioffe & Szegedy 2015（Batch Normalization, arXiv:1502.03167）
- 絵：キャラクターパック [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

ライセンス：CC BY-NC 4.0 — アン・サンソン「助手ハルの3次元実験室 EP.11 間違えながら学ぶアバボット」

---

<a id="uz"></a>

# Yordamchi Haruning 3 o‘lchovli laboratoriyasi · EP.11 — Xato qilib o‘rganadigan AbaBot

> 660 ta xatni (havola, belgilar soni, undov) fazoga joylaysiz va spamni ajratishda xato qilib turgan AbaBot **ko‘paytiradi · xatoni o‘lchaydi · o‘lchovlarni tenglashtiradi** — shu jarayonni kuzatasiz.
> Asl muallif: Ahn Sangsun, «Neyron tarmoq xato qilib o‘rganadi» interaktiv sharhi 6-qism ([asl sahifa](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)) — o‘sha soxta xatlar bilan 1–4-qismlar Haru versiyasida qayta hisoblangan.

- Sahifa: `index.html` (GitHub Pages, bitta fayl)
- Ishtirokchilar: Yordamchi Haru · AbaBot (o‘rganayotgan xat tasniflash roboti, maqtalsa ekrani yashil) · Meva pashshasi tadqiqotchisi (shubha) · Doktor (maslahat)
- Savol: **faqat xato qilib turgan AbaBot, xatoli xatlarga qarab spam ajratishni o‘rgana oladimi?**
- 2-qavat tajriba stoli: (22, 0, 10) · maxsus golограмма `perceptron`

## Til

Bu seriyani koreys asl nusxasi va 6 ta tarjimada ko‘rish mumkin.

- Tanlash: sahifaning yuqori menyusidagi 🌐 til tanlovi yoki o‘ng pastdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik o‘tish: koreys sahifasiga birinchi marta kirganda, brauzer tili qo‘llab-quvvatlanadigan bo‘lsa, o‘sha tildagi versiyaga o‘tiladi. Tarjima manzili orqali kirilsa, o‘sha holda ochiladi.
- Manzil oxiriga `?lang=en` kabi qo‘shsangiz, o‘sha tilda to‘g‘ridan-to‘g‘ri ochiladi.
- Tarjima fayllari `nom.tilkodi.html` ko‘rinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Ochish |
|---|---|---|
| 한국어 | `index.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Asosiy raqamlar (ko‘rilmagan xatlar bo‘yicha)

| Asosiy raqamlar | Ekrandagi qiymat | Kodda asl qiymat |
|---|---|---|
| Oson xatlar (ish va reklama spam) · perseptron | **1.000** | 1.0 (14 tuzatish, 3 aylanish, asos 0.714, test 105 ta) |
| Qiyin xatlar (yangiliklar va fishing) · ikki o‘qdan uch o‘q + standartlashtirish | **0.683 → 0.983** | 0.683 → 0.983 (asos 0.667, test 60 ta) |
| Qadam 1 · 200 qadamdan keyin xarajat · asl raqamlar → standartlashtirish | **9.210 → 0.136** | 9.21 → 0.136 |

Boshqa qiymatlar: qiyin xatlar, ikki o‘q perseptron 0.667 (100-aylanishda 72 ta xato) · asl raqamlar qadam 0.000001 xarajat 0.476, test 0.667 · standartlashtirish qadam 0.000001 xarajat 0.693, test 0.967 · xarajat idishi (b = 0) boshlang‘ich 2.209 → qadam 0.5, 60 qadam 0.068 / qadam 0.05 0.489 · XOR bukilishsiz 3/4, ikki ReLU 4/4

## Maʼlumot

`data/mails.csv` — asl muallifning **660 ta soxta xati** (numpy seed 0, haqiqiy xatlar emas). Bo‘lish CSV dagi `split` ustunidan olinadi (xat turining har biridan to‘rtdan biri test uchun).

| Tur | Javob | ta | To‘plam |
|---|---|---|---|
| Ish xatlari | Normal | 300 | Oson |
| Reklama spam | Spam | 120 | Oson |
| Yangiliklar | Normal | 160 | Qiyin |
| Fishing spam | Spam | 80 | Qiyin |

Ekran koordinatasi: x = havolalar soni (0–12), y (yuqori) = belgilar soni ÷ 700, z = undov belgilari soni (0–12).

## Qismlar (0-komiks + 10 ta, 40 ta replika)

| # | Qism | Sahna |
|---|---|---|
| 0 | Komiksda vaziyat | 4 kadrli komiks → xatlar nuqtaga aylanadi, koordinata to‘ri o‘sadi |
| 1 | Kirish: avval xato qilib o‘rganish natijasi | **3D** 660 xatning nuqtalar bulutti, qaror tekisligi, asosiy raqamlar |
| 2 | Ko‘paytir, qo‘sh, xato bo‘lsa tuzat (perseptron) | **3D** Poldagi qaror devori har bir xato xatda buriladi (14 marta) |
| 3 | Bitta chiziq yetmaganda | **3D** Poldagi chigallashgan qiyin xatlar, aylanishdagi xatolar soni |
| 4 | Bukilsa to‘planadi (faollashtirish funksiyasi) | Sigmoid va ReLU egri chiziqlari, XOR to‘rt holati |
| 5 | Qancha xato qilganini o‘lchab pastga tushamiz (xarajat · gradiyent tushish) | **3D** Xarajat idishi ustida dumalaydigan to‘p, qadam 0.5 / 0.05 |
| 6 | Uchinchi o‘q va o‘lchovlarni tenglashtirish (normallashtirish) | **3D** Belgilar balandligida ko‘tarilgan xatlar, asl raqamlar va standartlashtirish xarajatlari, qaror tekisligi |
| 7 | Haqiqatan o‘rgandimmi? | Ko‘rilmagan xatlardagi to‘g‘ri topish ulushi ustunlari |
| 8 | Xronologiya | **3D** Ustunli xronologiya |
| 9 | Kod va natija | Natija jadvali, kod qatorlarini ajratish |
| 10 | Xulosa va narx | **3D** Nuqtalar bulutti va qaror tekisligiga qaytish |

Oxirgi hodisa: piksel qog‘oz parchalari, 6 ta natija kartasi, Haru, AbaBot va Meva pashshasi navbat bilan xayrlashadi (AbaBot ekrani yashil).

## Papka

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Qayta yaratish

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Manba

- Asl muallif: Ahn Sangsun, «Neyron tarmoq xato qilib o‘rganadi», CC BY-NC 4.0
- Xronologiya: Cauchy 1847 (gradiyent tushish) · Rosenblatt 1958 (perseptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (teskari tarqalish) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Rasmlar: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) belgilar to‘plami

Litsenziya: CC BY-NC 4.0 — Ahn Sangsun, «Yordamchi Haruning 3 o‘lchovli laboratoriyasi EP.11 Xato qilib o‘rganadigan AbaBot»

---

<a id="ru"></a>

# Трёхмерная лаборатория Хару · эпизод 11 — АбаБот учится на своих ошибках

> Наносим 660 писем в пространство (ссылки, число знаков, восклицательные знаки) и смотрим, как АбаБот, который поначалу только ошибался при разделении спама, **перемножает, считает ошибку и выравнивает масштаб**.
> Оригинал: Ан Сангсун, «Нейросеть учится на своих ошибках», интерактивный разбор, часть 6 ([страница оригинала](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)). Части 1–4 пересчитаны на тех же вымышленных письмах в версии Хару.

- Страница: `index.html` (GitHub Pages, один файл)
- Персонажи: ассистентка Хару · АбаБот (ученик-классификатор писем, зелёный экран при похвале) · Исследователь-дрозофила (сомнения) · Доктор (подсказки)
- Вопрос: **сможет ли АбаБот, который только ошибался, научиться разделять спам по ошибочным письмам?**
- Опытный стенд 2 этажа: (22, 0, 10) · отдельная голограмма `perceptron`

## Язык

Этот цикл доступен на корейском оригинале и на шести языках перевода.

- Как выбрать: в верхнем меню выберите язык в поле 🌐 или в баннере 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, страница перейдёт на соответствующую языковую версию. Адрес перевода открывается как есть.
- Чтобы открыть сразу на нужном языке, добавьте к адресу `?lang=en` (или другой код).
- Файлы языковых версий называются `имя.код_языка.html`.

<!-- i18n:langtable -->
| Язык | Файл | Открыть |
|---|---|---|
| 한국어 | `index.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Ключевые числа (на новых письмах)

| Ключевое число | Значение на экране | Исходное значение в коде |
|---|---|---|
| Простые письма (рабочие против рекламного спама) · перцептрон | **1.000** | 1.0 (14 исправлений, 3 круга, базовый 0.714, 105 писем в проверке) |
| Трудные письма (рассылки против фишинга) · две оси → три оси + стандартизация | **0.683 → 0.983** | 0.683 → 0.983 (базовый 0.667, 60 писем в проверке) |
| Шаг 1 · потери через 200 шагов · исходные числа → стандартизация | **9.210 → 0.136** | 9.21 → 0.136 |

Прочие значения: трудные письма, перцептрон на двух осях 0.667 (72 ошибки на 100-м круге) · исходные числа, шаг 0.000001, потери 0.476, проверка 0.667 · стандартизация, шаг 0.000001, потери 0.693, проверка 0.967 · чаша потерь (b = 0) старт 2.209 → шаг 0.5, 60 шагов 0.068 / шаг 0.05 0.489 · XOR без изгиба 3/4, два ReLU 4/4

## данные

`data/mails.csv` — **вымышленные 660 писем** из оригинала (numpy seed 0, не настоящая почта). Разбиение берётся из столбца `split` в CSV (четверть писем каждого типа — в проверку).

| Тип | Ответ | шт. | Набор |
|---|---|---|---|
| Рабочее письмо | обычное | 300 | простые |
| Рекламный спам | спам | 120 | простые |
| Рассылка | обычное | 160 | трудные |
| Фишинговый спам | спам | 80 | трудные |

Координаты экрана: x = число ссылок (0–12), y (вверх) = число знаков ÷ 700, z = число восклицательных знаков (0–12).

## Части (комикс 0 + 10 частей, 40 реплик)

| # | Часть | Сцена |
|---|---|---|
| 0 | Ситуация в комиксе | Комикс из четырёх кадров → конверты становятся точками, сетка координат растёт |
| 1 | Вступление: сначала результат после ошибок | **3D** облако из 660 писем, плоскость решения, ключевые числа |
| 2 | Перемножаем, складываем, ошибаемся — исправляем (перцептрон) | **3D** стена решения на полу поворачивается при каждой ошибке (14 раз) |
| 3 | Когда одной линии мало | **3D** трудные письма на полу перемешаны, ошибки по кругам |
| 4 | Нужно изгибать, чтобы складывать слои (функция активации) | Кривые сигмоиды и ReLU, четыре случая XOR |
| 5 | Измеряем ошибку и спускаемся (функция потерь · градиентный спуск) | **3D** шарик катится по чаше потерь, шаги 0.5 / 0.05 |
| 6 | Третья ось и выравнивание масштаба (регуляризация) | **3D** письма, поднятые по числу знаков, потери с исходными числами и со стандартизацией, плоскость решения |
| 7 | Выучили ли? | Столбики: доля правильных на новых письмах |
| 8 | Хронология | **3D** столбчатая хронология |
| 9 | Код и результаты | Таблица итогов, подсветка строк кода |
| 10 | Итоги и цена | **3D** облако точек и плоскость решения возвращаются |

Финал: пиксельные конфетти, шесть карточек результатов, Хару, АбаБот и дрозофила прощаются по очереди (экран АбаБота зелёный).

## Папка

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Сделать заново

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Источник

- Оригинал: Ан Сангсун, «Нейросеть учится на своих ошибках», CC BY-NC 4.0
- Хронология: Cauchy 1847 (градиентный спуск) · Rosenblatt 1958 (перцептрон) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (обратное распространение) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Рисунки: набор персонажей [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

Лицензия: CC BY-NC 4.0 — Ан Сангсун, «Трёхмерная лаборатория Хару, эпизод 11: АбаБот учится на своих ошибках»

---

<a id="vi"></a>

# Phòng thí nghiệm 3D của trợ lý Haru · TẬP 11 — AbaBot học bằng cách sai

> Chấm 660 email lên không gian (số liên kết, số ký tự, số dấu chấm than), xem AbaBot — vốn chỉ biết sai — học dần bằng **cách nhân, đo độ sai theo mức sai và căn chỉnh thang đo**.
> Bản gốc: Ahn Sangsun, "Mạng nơ-ron học bằng cách sai" giải thích tương tác tập 6 ([trang gốc](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)) — dùng cùng email giả để tính lại phần 1–4 theo phiên bản Haru.

- Trang: `index.html` (GitHub Pages, một tệp)
- Nhân vật: trợ lý Haru · AbaBot (robot phân loại thư đang học, màn hình chuyển xanh khi được khen) · Nhà nghiên cứu Ruồi giấm (phụ trách hoài nghi) · Tiến sĩ (gợi ý)
- Câu hỏi: **AbaBot chỉ biết sai, liệu có học phân loại thư thật không?**
- Bàn thí nghiệm tầng 2: (22, 0, 10) · hologram riêng `perceptron`

## Ngôn ngữ

Loạt bài này có bản gốc tiếng Hàn và 6 bản dịch.

- Cách chọn: chọn trong ô 🌐 ngôn ngữ trên thanh menu cùng cùng, hoặc trên banner 🌐 góc dưới bên phải. Ngôn ngữ đã chọn được trình duyệt ghi nhớ.
- Tự chuyển: khi vào trang tiếng Hàn lần đầu, nếu ngôn ngữ trình duyệt được hỗ trợ thì tự chuyển sang bản ngôn ngữ đó. Vào bằng địa chỉ bản dịch thì mở đúng bản đó.
- Thêm `?lang=en` vào cuối địa chỉ để mở thẳng bằng ngôn ngữ đó.
- Tệp bản ngôn ngữ có dạng `tên.mãngônngữ.html`.

<!-- i18n:langtable -->
| Ngôn ngữ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Các con số chính (theo email chưa từng thấy)

| Con số chính | Giá trị trên màn hình | Giá trị gốc khi tái tạo mã |
|---|---|---|
| Email dễ (công việc và quảng cáo) · perceptron | **1.000** | 1.0 (sửa 14 lần, 3 vòng, đường cơ sở 0.714, kiểm tra 105 thư) |
| Email khó (bản tin và lừa đảo) · hai trục sàn → ba trục + chuẩn hóa | **0.683 → 0.983** | 0.683 → 0.983 (đường cơ sở 0.667, kiểm tra 60 thư) |
| Bước 1 · chi phí sau 200 bước · số gốc → chuẩn hóa | **9.210 → 0.136** | 9.21 → 0.136 |

Giá trị khác: email khó hai trục sàn perceptron 0.667 (vòng 100 còn sai 72 thư) · số gốc bước 0.000001 chi phí 0.476 · kiểm tra 0.667 · chuẩn hóa bước 0.000001 chi phí 0.693 · kiểm tra 0.967 · bát chi phí (b = 0) xuất phát 2.209 → bước 0.5 sau 60 bước 0.068 / bước 0.05 0.489 · XOR không gãy 3/4, hai ReLU 4/4

## Dữ liệu

`data/mails.csv` — **660 email giả** của bản gốc (numpy seed 0, không phải email thật). Chia tập dùng đúng cột `split` trong CSV (1/4 mỗi loại email dùng để kiểm tra).

| Loại | Nhãn | thư | Tập |
|---|---|---|---|
| Thư công việc | Bình thường | 300 | Dễ |
| Quảng cáo | Thư rác | 120 | Dễ |
| Bản tin | Bình thường | 160 | Khó |
| Lừa đảo | Thư rác | 80 | Khó |

Tọa độ màn hình: x = số liên kết (0~12), y (lên trên) = số ký tự ÷ 700, z = số dấu chấm than (0~12).

## Phần (phần 0 truyện tranh + 10 phần, 40 câu thoại)

| # | Phần | Cảnh |
|---|---|---|
| 0 | Tình huống qua truyện tranh | Truyện tranh 4 khung → phong bì thành điểm và lưới tọa độ lớn lên |
| 1 | Mở đầu: kết quả trước đã | **3D** đám mây 660 điểm, mặt phân định, con số chính |
| 2 | Nhân, cộng, sai thì sửa (perceptron) | **3D** bức tường phân định trên sàn xoay mỗi lần thư sai (14 lần) |
| 3 | Khi một đường thẳng không đủ | **3D** email khó quấn nhau trên sàn, số sai theo từng vòng |
| 4 | Phải bẻ cong mới chồng được (hàm kích hoạt) | Đường cong sigmoid·ReLU, bốn trường hợp XOR |
| 5 | Đo độ sai và đi xuống (chi phí · hạ gradient) | **3D** quả bóng lăn trên bát chi phí, bước 0.5 / 0.05 |
| 6 | Trục thứ ba và căn chỉnh thang đo (chuẩn hóa) | **3D** thư nâng theo số ký tự, chi phí số gốc và chuẩn hóa, mặt phân định |
| 7 | Học tốt chưa? | Cột tỉ lệ đúng với email chưa từng thấy |
| 8 | Niên biểu | **3D** niên biểu dạng cột |
| 9 | Mã và kết quả | Bảng kết quả, làm sáng dòng mã |
| 10 | Tổng kết và cái giá | **3D** quay về đám mây điểm và mặt phân định |

Kết thúc: giấy màu pixel, 6 thẻ kết quả, Haru·AbaBot·Ruồi giấm lần lượt chào (màn hình AbaBot chuyển xanh).

## Thư mục

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Làm lại

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Nguồn

- Bản gốc: Ahn Sangsun, "Mạng nơ-ron học bằng cách sai", CC BY-NC 4.0
- Niên biểu: Cauchy 1847 (hạ gradient) · Rosenblatt 1958 (perceptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (lan truyền ngược) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Hình: bộ nhân vật [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

Giấy phép: CC BY-NC 4.0 — Ahn Sangsun, "Phòng thí nghiệm 3D của trợ lý Haru TẬP 11 AbaBot học bằng cách sai"

---

<a id="en"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

# Assistant Haru's 3D Lab · EP.11 — AbaBot Learns by Getting It Wrong

> Plot 660 emails in a (links, character count, exclamation marks) space, and watch AbaBot, who kept getting spam wrong, learn by **multiplying, measuring its mistakes, and calibrating its scales**.
> Original: Ahn Sangsun, "Neural Nets Learn by Getting It Wrong" interactive commentary Part 6 ([original page](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)). Core Parts 1–4 are recomputed in the Haru version on the same fictional emails.

- Page: `index.html` (GitHub Pages, a single file)
- Cast: Assistant Haru · AbaBot (the mail-sorting robot that learns; its screen turns green when praised) · Fruit Fly Researcher (the skeptic) · Doctor (hints)
- Question: **Can AbaBot, who only got things wrong, learn to sort spam from the mails it got wrong?**
- Second-floor lab bench: (22, 0, 10) · dedicated hologram `perceptron`

## Language

This series is available in the original Korean and six foreign-language editions.

- To choose: use the 🌐 language selector in the top menu, or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Automatic switch: on first visiting the Korean page, if the browser language is supported, you're moved to that language edition. Opening a translated address opens it as is.
- Append `?lang=en` (or similar) to the address to open it in that language right away.
- Language edition files are named `name.languagecode.html`.

<!-- i18n:langtable -->
| Language | File name | View |
|---|---|---|
| 한국어 | `index.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Key numbers (on unseen emails)

| Key number | On-screen value | Original value in reproduction code |
|---|---|---|
| Easy emails (work vs ad spam) · perceptron | **1.000** | 1.0 (14 fixes, 3 rounds, baseline 0.714, test 105 mails) |
| Hard emails (newsletter vs phishing) · two floor axes → three axes + standardization | **0.683 → 0.983** | 0.683 → 0.983 (baseline 0.667, test 60 mails) |
| Step size 1 · cost after 200 steps · raw numbers → standardized | **9.210 → 0.136** | 9.21 → 0.136 |

Other values: hard emails, two-floor-axis perceptron 0.667 (72 mails wrong at round 100) · raw numbers, step size 0.000001, cost 0.476, test 0.667 · standardized, step size 0.000001, cost 0.693, test 0.967 · cost bowl (b = 0) start 2.209 → step size 0.5, 60 steps 0.068 / step size 0.05 0.489 · XOR without bend 3/4, two ReLUs 4/4

## Data

`data/mails.csv` — the **fictional 660 emails** from the original (numpy seed 0, not real emails). For the split, we use the `split` column in the CSV as is (a quarter of each mail type goes to the test set).

| Type | Label | mails | Set |
|---|---|---|---|
| Work email | Normal | 300 | Easy |
| Ad spam | Spam | 120 | Easy |
| Newsletter | Normal | 160 | Hard |
| Phishing spam | Spam | 80 | Hard |

Screen coordinates: x = link count (0–12), y (up) = character count ÷ 700, z = exclamation mark count (0–12).

## Parts (comic 0 + 10, 40 lines)

| # | Part | Scene |
|---|---|---|
| 0 | The situation in comic form | Four comic panels → envelopes become points and the coordinate grid grows |
| 1 | Intro: the results first, learned by getting it wrong | **3D** point cloud of 660 emails, decision plane, key numbers |
| 2 | Multiply, add, and fix mistakes (perceptron) | **3D** the decision wall on the floor plane turns with each wrong mail (14 times) |
| 3 | When one line isn't enough | **3D** hard emails tangled on the floor, wrong count per round |
| 4 | It has to bend to stack up (activation function) | Sigmoid and ReLU curves, the four XOR cases |
| 5 | Measure how wrong you are and go downhill (cost · gradient descent) | **3D** a ball rolling over the cost bowl, step sizes 0.5 / 0.05 |
| 6 | Calibrating the third axis and the scales (regularization) | **3D** emails lifted by character count, raw vs standardized cost, decision plane |
| 7 | Did it really learn? | Bar chart of the share correct on unseen emails |
| 8 | Timeline | **3D** bar timeline |
| 9 | Code and results | Results table, code lines highlighted |
| 10 | Summary and the price | **3D** back to the point cloud and decision plane |

Ending event: pixel confetti, six result cards, and Haru, AbaBot, and the Fruit Fly Researcher greet you in turn (AbaBot's screen is green).

## Folder

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Rebuild

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Sources

- Original: Ahn Sangsun, "Neural Nets Learn by Getting It Wrong," CC BY-NC 4.0
- Timeline: Cauchy 1847 (gradient descent) · Rosenblatt 1958 (perceptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (backpropagation) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Art: character pack [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

License: CC BY-NC 4.0 — Ahn Sangsun, "Haru's 3D Lab EP.11 AbaBot Learns by Getting It Wrong"

---

<a id="en"></a>

# Assistant Haru's 3D Lab · EP.11 — AbaBot Learns by Getting It Wrong

> Plot 660 emails in a (links, character count, exclamation marks) space, and watch AbaBot, who kept getting spam wrong, learn by **multiplying, measuring its mistakes, and calibrating its scales**.
> Original: Ahn Sangsun, "Neural Nets Learn by Getting It Wrong" interactive commentary Part 6 ([original page](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)). Core Parts 1–4 are recomputed in the Haru version on the same fictional emails.

- Page: `index.html` (GitHub Pages, a single file)
- Cast: Assistant Haru · AbaBot (the mail-sorting robot that learns; its screen turns green when praised) · Fruit Fly Researcher (the skeptic) · Doctor (hints)
- Question: **Can AbaBot, who only got things wrong, learn to sort spam from the mails it got wrong?**
- Second-floor lab bench: (22, 0, 10) · dedicated hologram `perceptron`

## Language

This series is available in the original Korean and six foreign-language editions.

- To choose: use the 🌐 language selector in the top menu, or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Automatic switch: on first visiting the Korean page, if the browser language is supported, you're moved to that language edition. Opening a translated address opens it as is.
- Append `?lang=en` (or similar) to the address to open it in that language right away.
- Language edition files are named `name.languagecode.html`.

<!-- i18n:langtable -->
| Language | File name | View |
|---|---|---|
| 한국어 | `index.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Key numbers (on unseen emails)

| Key number | On-screen value | Original value in reproduction code |
|---|---|---|
| Easy emails (work vs ad spam) · perceptron | **1.000** | 1.0 (14 fixes, 3 rounds, baseline 0.714, test 105 mails) |
| Hard emails (newsletter vs phishing) · two floor axes → three axes + standardization | **0.683 → 0.983** | 0.683 → 0.983 (baseline 0.667, test 60 mails) |
| Step size 1 · cost after 200 steps · raw numbers → standardized | **9.210 → 0.136** | 9.21 → 0.136 |

Other values: hard emails, two-floor-axis perceptron 0.667 (72 mails wrong at round 100) · raw numbers, step size 0.000001, cost 0.476, test 0.667 · standardized, step size 0.000001, cost 0.693, test 0.967 · cost bowl (b = 0) start 2.209 → step size 0.5, 60 steps 0.068 / step size 0.05 0.489 · XOR without bend 3/4, two ReLUs 4/4

## Data

`data/mails.csv` — the **fictional 660 emails** from the original (numpy seed 0, not real emails). For the split, we use the `split` column in the CSV as is (a quarter of each mail type goes to the test set).

| Type | Label | mails | Set |
|---|---|---|---|
| Work email | Normal | 300 | Easy |
| Ad spam | Spam | 120 | Easy |
| Newsletter | Normal | 160 | Hard |
| Phishing spam | Spam | 80 | Hard |

Screen coordinates: x = link count (0–12), y (up) = character count ÷ 700, z = exclamation mark count (0–12).

## Parts (comic 0 + 10, 40 lines)

| # | Part | Scene |
|---|---|---|
| 0 | The situation in comic form | Four comic panels → envelopes become points and the coordinate grid grows |
| 1 | Intro: the results first, learned by getting it wrong | **3D** point cloud of 660 emails, decision plane, key numbers |
| 2 | Multiply, add, and fix mistakes (perceptron) | **3D** the decision wall on the floor plane turns with each wrong mail (14 times) |
| 3 | When one line isn't enough | **3D** hard emails tangled on the floor, wrong count per round |
| 4 | It has to bend to stack up (activation function) | Sigmoid and ReLU curves, the four XOR cases |
| 5 | Measure how wrong you are and go downhill (cost · gradient descent) | **3D** a ball rolling over the cost bowl, step sizes 0.5 / 0.05 |
| 6 | Calibrating the third axis and the scales (regularization) | **3D** emails lifted by character count, raw vs standardized cost, decision plane |
| 7 | Did it really learn? | Bar chart of the share correct on unseen emails |
| 8 | Timeline | **3D** bar timeline |
| 9 | Code and results | Results table, code lines highlighted |
| 10 | Summary and the price | **3D** back to the point cloud and decision plane |

Ending event: pixel confetti, six result cards, and Haru, AbaBot, and the Fruit Fly Researcher greet you in turn (AbaBot's screen is green).

## Folder

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Rebuild

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Sources

- Original: Ahn Sangsun, "Neural Nets Learn by Getting It Wrong," CC BY-NC 4.0
- Timeline: Cauchy 1847 (gradient descent) · Rosenblatt 1958 (perceptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (backpropagation) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Art: character pack [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

License: CC BY-NC 4.0 — Ahn Sangsun, "Haru's 3D Lab EP.11 AbaBot Learns by Getting It Wrong"

---

<a id="zh"></a>

# 助手哈鲁的三维实验室 · EP.11 — 边错边学的算盘宝

> 把 660 封邮件标到（链接、字数、感叹号）空间里，看只会判错的算盘宝如何 **相乘 · 计算误差 · 对齐刻度** 地学习。
> 原作：安尚善，《神经网络边错边学》交互解读第6篇（[原作页面](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)）——用同样的模拟邮件，把核心的第1~4篇按哈鲁版本重新计算。

- 页面：`index.html`（GitHub Pages，单文件）
- 角色：助手哈鲁 · 算盘宝（学习邮件分类的机器人，获得表扬时屏幕变绿）· 果蝇研究员（负责质疑）· 博士（提示）
- 问题：**只会判错的算盘宝，能否只靠判错的邮件学会分拣垃圾邮件？**
- 二层实验台：(22, 0, 10) · 专用全息 `perceptron`

## 语言

本系列有韩文原版和 6 个外语版本可以阅读。

- 选择方法：在页面顶部菜单的 🌐 语言选择框或右下角的 🌐 横幅中选择。所选语言会保存在浏览器中。
- 自动切换：首次进入韩文页面时，如果浏览器语言是支持的语言，会自动切换到对应语言版。通过译本地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，可直接以该语言打开。
- 语言版文件名为 `名称.语言代码.html`。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接查看 |
|---|---|---|
| 한국어 | `index.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 核心数字（以未见过的邮件为准）

| 核心数字 | 页面数值 | 复现代码原始值 |
|---|---|---|
| 简单邮件（业务 vs 广告垃圾）· 感知机 | **1.000** | 1.0（修正 14 次，3 轮，基准线 0.714，测试 105 封） |
| 难邮件（新闻 vs 钓鱼）· 地面两条轴 → 三条轴 + 标准化 | **0.683 → 0.983** | 0.683 → 0.983（基准线 0.667，测试 60 封） |
| 步长 1 · 200 步后的损失 · 原始数字 → 标准化 | **9.210 → 0.136** | 9.21 → 0.136 |

其他数值：难邮件地面两条轴感知机 0.667（第100轮判错 72 封）· 原始数字步长 0.000001 损失 0.476 · 测试 0.667 · 标准化步长 0.000001 损失 0.693 · 测试 0.967 · 损失碗（b = 0）起点 2.209 → 步长 0.5 走 60 步 0.068 / 步长 0.05 0.489 · XOR 无弯折 3/4，两个 ReLU 4/4

## 数据

`data/mails.csv` —— 原作的 **模拟邮件 660 封**（numpy seed 0，并非真实邮件）。划分直接使用 CSV 中的 `split` 列（每类邮件的四分之一作为测试）。

| 类别 | 标签 | 封 | 数据集 |
|---|---|---|---|
| 业务邮件 | 正常 | 300 | 简单 |
| 广告垃圾邮件 | 垃圾 | 120 | 简单 |
| 新闻邮件 | 正常 | 160 | 难 |
| 钓鱼垃圾邮件 | 垃圾 | 80 | 难 |

画面坐标：x = 链接数（0~12），y（上）= 字数 ÷ 700，z = 感叹号数（0~12）。

## 章节（第0张漫画 + 10 个，台词 40 句）

| # | 章节 | 场景 |
|---|---|---|
| 0 | 漫画看情境 | 漫画 4 张 → 信封变成点，坐标网格生长 |
| 1 | 开场：先看边错边学的结果 | **3D** 660 封邮件点云、判定面、核心数字 |
| 2 | 相乘、相加，判错就修正（感知机） | **3D** 地面上的判定墙随判错的邮件转动（第14次） |
| 3 | 一条线不够的时候 | **3D** 地面上缠在一起的难邮件，每轮判错的数量 |
| 4 | 要弯折才能叠加（激活函数） | Sigmoid · ReLU 曲线，XOR 四种情况 |
| 5 | 衡量错得多少，然后向下走（损失 · 梯度下降） | **3D** 在损失碗上滚动的小球，步长 0.5 / 0.05 |
| 6 | 第三条轴和刻度对齐（正则化） | **3D** 按字数抬起的邮件，原始数字与标准化的损失对比，判定面 |
| 7 | 真的学会了吗？ | 用未见过的邮件测得的正确率条形图 |
| 8 | 年表 | **3D** 柱状年表 |
| 9 | 代码与结果 | 结果表，代码行高亮 |
| 10 | 总结与代价 | **3D** 回到点云与判定面 |

结束事件：像素彩纸，6 张结果卡片，哈鲁、算盘宝、果蝇依次打招呼（算盘宝的屏幕变绿）。

## 文件夹

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## 重新生成

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## 出处

- 原作：安尚善，《神经网络边错边学》，CC BY-NC 4.0
- 年表：Cauchy 1847（梯度下降）· Rosenblatt 1958（感知机）· Minsky & Papert 1969（Perceptrons）· Rumelhart, Hinton & Williams 1986（反向传播）· Ioffe & Szegedy 2015（Batch Normalization, arXiv:1502.03167）
- 图像：角色包 [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

许可：CC BY-NC 4.0 —— 安尚善，《助手哈鲁的三维实验室 EP.11 边错边学的算盘宝》

---

<a id="ja"></a>

# 助手ハルの3次元実験室 · EP.11 — 間違えながら学ぶアバボット

> メール660通を（リンク数、文字数、感嘆符）の空間に打ち込み、スパムを仕分けては間違えてばかりいたアバボットが、**掛けて・間違えた分だけ測って・目盛りを合わせながら** 学んでいく過程をご覧ください。
> 原作：アン・サンソン「ニューラルネットワークは間違えながら学ぶ」インタラクティブ解説6話（[原作ページ](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)）— 同じ仮想メールでコアの1〜4話をハル版として計算し直しました。

- ページ：`index.html`（GitHub Pages、ファイル1つ）
- 登場人物：助手ハル · アバボット（間違えながら学ぶメール仕分けロボ、褒められると画面が緑）· ショウジョウバエ研究員（疑い担当）· 博士（ヒント）
- 問い：**間違えてばかりのアバボットは、間違えたメールだけを見てスパムの仕分けを学べるのか？**
- 2階の実験台：(22, 0, 10) · 専用ホログラム `perceptron`

## 言語

このシリーズは韓国語の原本と外国語版6種で見ることができます。

- 選び方：画面最上部のメニューにある🌐言語選択ボックス、または右下の🌐バナーから選びます。選んだ言語はブラウザに記憶されます。
- 自動切り替え：韓国語ページに初めて来たとき、ブラウザの言語が対応言語であればその言語版へ移ります。翻訳版のアドレスで開いた場合はそのまま開きます。
- アドレスの末尾に `?lang=en` のように付けると、その言語で直接開きます。
- 言語版ファイルは `名前.言語コード.html` の形式です。

<!-- i18n:langtable -->
| 言語 | ファイル名 | 直接見る |
|---|---|---|
| 한국어 | `index.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 主要な数字（初めて見るメールでの値）

| 主要な数字 | 画面の値 | 再現コードの元の値 |
|---|---|---|
| 簡単なメール（業務 vs 広告スパム）· パーセプトロン | **1.000** | 1.0（14回修正、3周、基準線 0.714、テスト105通） |
| 難しいメール（ニュースレター vs 詐欺）· 二つの軸 → 三つの軸 + 標準化 | **0.683 → 0.983** | 0.683 → 0.983（基準線 0.667、テスト60通） |
| 歩幅1 · 200歩後の損失 · 元の数字 → 標準化 | **9.210 → 0.136** | 9.21 → 0.136 |

その他の値：難しいメール・床の二つの軸パーセプトロン 0.667（100周目に72通を間違え）· 元の数字 歩幅0.000001 損失 0.476・テスト 0.667 · 標準化 歩幅0.000001 損失 0.693・テスト 0.967 · 損失の器（b = 0）出発 2.209 → 歩幅0.5 60歩 0.068 / 歩幅0.05 0.489 · XOR 折れ目なし 3/4、ReLU二つ 4/4

## データ

`data/mails.csv` — 原作の**仮想メール660通**（numpy seed 0、実際のメールではありません）。分割はCSVの `split` 列（メールの種類ごとに4分の1をテストに）をそのまま使います。

| 種類 | 正解 | 通 | セット |
|---|---|---|---|
| 業務メール | 正常 | 300 | 簡単 |
| 広告スパム | スパム | 120 | 簡単 |
| ニュースレター | 正常 | 160 | 難しい |
| 詐欺スパム | スパム | 80 | 難しい |

画面の座標：x = リンク数（0〜12）、y（上）= 文字数 ÷ 700、z = 感嘆符の数（0〜12）。

## パート（0番のまんが + 10個、せりふ40個）

| # | パート | 場面 |
|---|---|---|
| 0 | まんがで見る状況 | まんが4コマ → 封筒が点になり、座標の格子が育つ |
| 1 | 導入：間違えながら学んだ結果から | **3D** メール660通の点群、判定面、主要な数字 |
| 2 | 掛けて、足して、間違えたら直す（パーセプトロン） | **3D** 床の判定壁が間違えたメールごとに回る（14回） |
| 3 | 線一本ではうまくいかないとき | **3D** 床で絡み合った難しいメール、周回ごとの間違いの数 |
| 4 | 折れてこそ積み重なる（活性化関数） | シグモイド・ReLUの曲線、XORの四つの場合 |
| 5 | どれだけ間違えたかを測って降りていく（損失・勾配降下） | **3D** 損失の器の上を転がるボール、歩幅0.5 / 0.05 |
| 6 | 三つ目の軸と目盛り合わせ（正則化） | **3D** 文字数の高さに持ち上げたメール、元の数字 vs 標準化の損失、判定面 |
| 7 | ちゃんと学べたでしょうか？ | 初めて見るメールでの正解率の棒グラフ |
| 8 | 年表 | **3D** 棒の年表 |
| 9 | コードと結果 | 結果の表、コード行のハイライト |
| 10 | まとめと代償 | **3D** 点群と判定面に戻る |

エンディングイベント：ドット絵の紙吹雪、結果カード6枚、ハル・アバボット・ショウジョウバエが順番にあいさつ（アバボットの画面は緑）。

## フォルダ

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## 作り直す

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## 出典

- 原作：アン・サンソン「ニューラルネットワークは間違えながら学ぶ」、CC BY-NC 4.0
- 年表：Cauchy 1847（勾配降下）· Rosenblatt 1958（パーセプトロン）· Minsky & Papert 1969（Perceptrons）· Rumelhart, Hinton & Williams 1986（誤差逆伝播）· Ioffe & Szegedy 2015（Batch Normalization, arXiv:1502.03167）
- 絵：キャラクターパック [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

ライセンス：CC BY-NC 4.0 — アン・サンソン「助手ハルの3次元実験室 EP.11 間違えながら学ぶアバボット」

---

<a id="uz"></a>

# Yordamchi Haruning 3 o‘lchovli laboratoriyasi · EP.11 — Xato qilib o‘rganadigan AbaBot

> 660 ta xatni (havola, belgilar soni, undov) fazoga joylaysiz va spamni ajratishda xato qilib turgan AbaBot **ko‘paytiradi · xatoni o‘lchaydi · o‘lchovlarni tenglashtiradi** — shu jarayonni kuzatasiz.
> Asl muallif: Ahn Sangsun, «Neyron tarmoq xato qilib o‘rganadi» interaktiv sharhi 6-qism ([asl sahifa](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)) — o‘sha soxta xatlar bilan 1–4-qismlar Haru versiyasida qayta hisoblangan.

- Sahifa: `index.html` (GitHub Pages, bitta fayl)
- Ishtirokchilar: Yordamchi Haru · AbaBot (o‘rganayotgan xat tasniflash roboti, maqtalsa ekrani yashil) · Meva pashshasi tadqiqotchisi (shubha) · Doktor (maslahat)
- Savol: **faqat xato qilib turgan AbaBot, xatoli xatlarga qarab spam ajratishni o‘rgana oladimi?**
- 2-qavat tajriba stoli: (22, 0, 10) · maxsus golограмма `perceptron`

## Til

Bu seriyani koreys asl nusxasi va 6 ta tarjimada ko‘rish mumkin.

- Tanlash: sahifaning yuqori menyusidagi 🌐 til tanlovi yoki o‘ng pastdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik o‘tish: koreys sahifasiga birinchi marta kirganda, brauzer tili qo‘llab-quvvatlanadigan bo‘lsa, o‘sha tildagi versiyaga o‘tiladi. Tarjima manzili orqali kirilsa, o‘sha holda ochiladi.
- Manzil oxiriga `?lang=en` kabi qo‘shsangiz, o‘sha tilda to‘g‘ridan-to‘g‘ri ochiladi.
- Tarjima fayllari `nom.tilkodi.html` ko‘rinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Ochish |
|---|---|---|
| 한국어 | `index.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Asosiy raqamlar (ko‘rilmagan xatlar bo‘yicha)

| Asosiy raqamlar | Ekrandagi qiymat | Kodda asl qiymat |
|---|---|---|
| Oson xatlar (ish va reklama spam) · perseptron | **1.000** | 1.0 (14 tuzatish, 3 aylanish, asos 0.714, test 105 ta) |
| Qiyin xatlar (yangiliklar va fishing) · ikki o‘qdan uch o‘q + standartlashtirish | **0.683 → 0.983** | 0.683 → 0.983 (asos 0.667, test 60 ta) |
| Qadam 1 · 200 qadamdan keyin xarajat · asl raqamlar → standartlashtirish | **9.210 → 0.136** | 9.21 → 0.136 |

Boshqa qiymatlar: qiyin xatlar, ikki o‘q perseptron 0.667 (100-aylanishda 72 ta xato) · asl raqamlar qadam 0.000001 xarajat 0.476, test 0.667 · standartlashtirish qadam 0.000001 xarajat 0.693, test 0.967 · xarajat idishi (b = 0) boshlang‘ich 2.209 → qadam 0.5, 60 qadam 0.068 / qadam 0.05 0.489 · XOR bukilishsiz 3/4, ikki ReLU 4/4

## Maʼlumot

`data/mails.csv` — asl muallifning **660 ta soxta xati** (numpy seed 0, haqiqiy xatlar emas). Bo‘lish CSV dagi `split` ustunidan olinadi (xat turining har biridan to‘rtdan biri test uchun).

| Tur | Javob | ta | To‘plam |
|---|---|---|---|
| Ish xatlari | Normal | 300 | Oson |
| Reklama spam | Spam | 120 | Oson |
| Yangiliklar | Normal | 160 | Qiyin |
| Fishing spam | Spam | 80 | Qiyin |

Ekran koordinatasi: x = havolalar soni (0–12), y (yuqori) = belgilar soni ÷ 700, z = undov belgilari soni (0–12).

## Qismlar (0-komiks + 10 ta, 40 ta replika)

| # | Qism | Sahna |
|---|---|---|
| 0 | Komiksda vaziyat | 4 kadrli komiks → xatlar nuqtaga aylanadi, koordinata to‘ri o‘sadi |
| 1 | Kirish: avval xato qilib o‘rganish natijasi | **3D** 660 xatning nuqtalar bulutti, qaror tekisligi, asosiy raqamlar |
| 2 | Ko‘paytir, qo‘sh, xato bo‘lsa tuzat (perseptron) | **3D** Poldagi qaror devori har bir xato xatda buriladi (14 marta) |
| 3 | Bitta chiziq yetmaganda | **3D** Poldagi chigallashgan qiyin xatlar, aylanishdagi xatolar soni |
| 4 | Bukilsa to‘planadi (faollashtirish funksiyasi) | Sigmoid va ReLU egri chiziqlari, XOR to‘rt holati |
| 5 | Qancha xato qilganini o‘lchab pastga tushamiz (xarajat · gradiyent tushish) | **3D** Xarajat idishi ustida dumalaydigan to‘p, qadam 0.5 / 0.05 |
| 6 | Uchinchi o‘q va o‘lchovlarni tenglashtirish (normallashtirish) | **3D** Belgilar balandligida ko‘tarilgan xatlar, asl raqamlar va standartlashtirish xarajatlari, qaror tekisligi |
| 7 | Haqiqatan o‘rgandimmi? | Ko‘rilmagan xatlardagi to‘g‘ri topish ulushi ustunlari |
| 8 | Xronologiya | **3D** Ustunli xronologiya |
| 9 | Kod va natija | Natija jadvali, kod qatorlarini ajratish |
| 10 | Xulosa va narx | **3D** Nuqtalar bulutti va qaror tekisligiga qaytish |

Oxirgi hodisa: piksel qog‘oz parchalari, 6 ta natija kartasi, Haru, AbaBot va Meva pashshasi navbat bilan xayrlashadi (AbaBot ekrani yashil).

## Papka

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Qayta yaratish

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Manba

- Asl muallif: Ahn Sangsun, «Neyron tarmoq xato qilib o‘rganadi», CC BY-NC 4.0
- Xronologiya: Cauchy 1847 (gradiyent tushish) · Rosenblatt 1958 (perseptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (teskari tarqalish) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Rasmlar: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) belgilar to‘plami

Litsenziya: CC BY-NC 4.0 — Ahn Sangsun, «Yordamchi Haruning 3 o‘lchovli laboratoriyasi EP.11 Xato qilib o‘rganadigan AbaBot»

---

<a id="ru"></a>

# Трёхмерная лаборатория Хару · эпизод 11 — АбаБот учится на своих ошибках

> Наносим 660 писем в пространство (ссылки, число знаков, восклицательные знаки) и смотрим, как АбаБот, который поначалу только ошибался при разделении спама, **перемножает, считает ошибку и выравнивает масштаб**.
> Оригинал: Ан Сангсун, «Нейросеть учится на своих ошибках», интерактивный разбор, часть 6 ([страница оригинала](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)). Части 1–4 пересчитаны на тех же вымышленных письмах в версии Хару.

- Страница: `index.html` (GitHub Pages, один файл)
- Персонажи: ассистентка Хару · АбаБот (ученик-классификатор писем, зелёный экран при похвале) · Исследователь-дрозофила (сомнения) · Доктор (подсказки)
- Вопрос: **сможет ли АбаБот, который только ошибался, научиться разделять спам по ошибочным письмам?**
- Опытный стенд 2 этажа: (22, 0, 10) · отдельная голограмма `perceptron`

## Язык

Этот цикл доступен на корейском оригинале и на шести языках перевода.

- Как выбрать: в верхнем меню выберите язык в поле 🌐 или в баннере 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, страница перейдёт на соответствующую языковую версию. Адрес перевода открывается как есть.
- Чтобы открыть сразу на нужном языке, добавьте к адресу `?lang=en` (или другой код).
- Файлы языковых версий называются `имя.код_языка.html`.

<!-- i18n:langtable -->
| Язык | Файл | Открыть |
|---|---|---|
| 한국어 | `index.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Ключевые числа (на новых письмах)

| Ключевое число | Значение на экране | Исходное значение в коде |
|---|---|---|
| Простые письма (рабочие против рекламного спама) · перцептрон | **1.000** | 1.0 (14 исправлений, 3 круга, базовый 0.714, 105 писем в проверке) |
| Трудные письма (рассылки против фишинга) · две оси → три оси + стандартизация | **0.683 → 0.983** | 0.683 → 0.983 (базовый 0.667, 60 писем в проверке) |
| Шаг 1 · потери через 200 шагов · исходные числа → стандартизация | **9.210 → 0.136** | 9.21 → 0.136 |

Прочие значения: трудные письма, перцептрон на двух осях 0.667 (72 ошибки на 100-м круге) · исходные числа, шаг 0.000001, потери 0.476, проверка 0.667 · стандартизация, шаг 0.000001, потери 0.693, проверка 0.967 · чаша потерь (b = 0) старт 2.209 → шаг 0.5, 60 шагов 0.068 / шаг 0.05 0.489 · XOR без изгиба 3/4, два ReLU 4/4

## данные

`data/mails.csv` — **вымышленные 660 писем** из оригинала (numpy seed 0, не настоящая почта). Разбиение берётся из столбца `split` в CSV (четверть писем каждого типа — в проверку).

| Тип | Ответ | шт. | Набор |
|---|---|---|---|
| Рабочее письмо | обычное | 300 | простые |
| Рекламный спам | спам | 120 | простые |
| Рассылка | обычное | 160 | трудные |
| Фишинговый спам | спам | 80 | трудные |

Координаты экрана: x = число ссылок (0–12), y (вверх) = число знаков ÷ 700, z = число восклицательных знаков (0–12).

## Части (комикс 0 + 10 частей, 40 реплик)

| # | Часть | Сцена |
|---|---|---|
| 0 | Ситуация в комиксе | Комикс из четырёх кадров → конверты становятся точками, сетка координат растёт |
| 1 | Вступление: сначала результат после ошибок | **3D** облако из 660 писем, плоскость решения, ключевые числа |
| 2 | Перемножаем, складываем, ошибаемся — исправляем (перцептрон) | **3D** стена решения на полу поворачивается при каждой ошибке (14 раз) |
| 3 | Когда одной линии мало | **3D** трудные письма на полу перемешаны, ошибки по кругам |
| 4 | Нужно изгибать, чтобы складывать слои (функция активации) | Кривые сигмоиды и ReLU, четыре случая XOR |
| 5 | Измеряем ошибку и спускаемся (функция потерь · градиентный спуск) | **3D** шарик катится по чаше потерь, шаги 0.5 / 0.05 |
| 6 | Третья ось и выравнивание масштаба (регуляризация) | **3D** письма, поднятые по числу знаков, потери с исходными числами и со стандартизацией, плоскость решения |
| 7 | Выучили ли? | Столбики: доля правильных на новых письмах |
| 8 | Хронология | **3D** столбчатая хронология |
| 9 | Код и результаты | Таблица итогов, подсветка строк кода |
| 10 | Итоги и цена | **3D** облако точек и плоскость решения возвращаются |

Финал: пиксельные конфетти, шесть карточек результатов, Хару, АбаБот и дрозофила прощаются по очереди (экран АбаБота зелёный).

## Папка

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Сделать заново

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Источник

- Оригинал: Ан Сангсун, «Нейросеть учится на своих ошибках», CC BY-NC 4.0
- Хронология: Cauchy 1847 (градиентный спуск) · Rosenblatt 1958 (перцептрон) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (обратное распространение) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Рисунки: набор персонажей [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

Лицензия: CC BY-NC 4.0 — Ан Сангсун, «Трёхмерная лаборатория Хару, эпизод 11: АбаБот учится на своих ошибках»

---

<a id="vi"></a>

# Phòng thí nghiệm 3D của trợ lý Haru · TẬP 11 — AbaBot học bằng cách sai

> Chấm 660 email lên không gian (số liên kết, số ký tự, số dấu chấm than), xem AbaBot — vốn chỉ biết sai — học dần bằng **cách nhân, đo độ sai theo mức sai và căn chỉnh thang đo**.
> Bản gốc: Ahn Sangsun, "Mạng nơ-ron học bằng cách sai" giải thích tương tác tập 6 ([trang gốc](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)) — dùng cùng email giả để tính lại phần 1–4 theo phiên bản Haru.

- Trang: `index.html` (GitHub Pages, một tệp)
- Nhân vật: trợ lý Haru · AbaBot (robot phân loại thư đang học, màn hình chuyển xanh khi được khen) · Nhà nghiên cứu Ruồi giấm (phụ trách hoài nghi) · Tiến sĩ (gợi ý)
- Câu hỏi: **AbaBot chỉ biết sai, liệu có học phân loại thư thật không?**
- Bàn thí nghiệm tầng 2: (22, 0, 10) · hologram riêng `perceptron`

## Ngôn ngữ

Loạt bài này có bản gốc tiếng Hàn và 6 bản dịch.

- Cách chọn: chọn trong ô 🌐 ngôn ngữ trên thanh menu cùng cùng, hoặc trên banner 🌐 góc dưới bên phải. Ngôn ngữ đã chọn được trình duyệt ghi nhớ.
- Tự chuyển: khi vào trang tiếng Hàn lần đầu, nếu ngôn ngữ trình duyệt được hỗ trợ thì tự chuyển sang bản ngôn ngữ đó. Vào bằng địa chỉ bản dịch thì mở đúng bản đó.
- Thêm `?lang=en` vào cuối địa chỉ để mở thẳng bằng ngôn ngữ đó.
- Tệp bản ngôn ngữ có dạng `tên.mãngônngữ.html`.

<!-- i18n:langtable -->
| Ngôn ngữ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Các con số chính (theo email chưa từng thấy)

| Con số chính | Giá trị trên màn hình | Giá trị gốc khi tái tạo mã |
|---|---|---|
| Email dễ (công việc và quảng cáo) · perceptron | **1.000** | 1.0 (sửa 14 lần, 3 vòng, đường cơ sở 0.714, kiểm tra 105 thư) |
| Email khó (bản tin và lừa đảo) · hai trục sàn → ba trục + chuẩn hóa | **0.683 → 0.983** | 0.683 → 0.983 (đường cơ sở 0.667, kiểm tra 60 thư) |
| Bước 1 · chi phí sau 200 bước · số gốc → chuẩn hóa | **9.210 → 0.136** | 9.21 → 0.136 |

Giá trị khác: email khó hai trục sàn perceptron 0.667 (vòng 100 còn sai 72 thư) · số gốc bước 0.000001 chi phí 0.476 · kiểm tra 0.667 · chuẩn hóa bước 0.000001 chi phí 0.693 · kiểm tra 0.967 · bát chi phí (b = 0) xuất phát 2.209 → bước 0.5 sau 60 bước 0.068 / bước 0.05 0.489 · XOR không gãy 3/4, hai ReLU 4/4

## Dữ liệu

`data/mails.csv` — **660 email giả** của bản gốc (numpy seed 0, không phải email thật). Chia tập dùng đúng cột `split` trong CSV (1/4 mỗi loại email dùng để kiểm tra).

| Loại | Nhãn | thư | Tập |
|---|---|---|---|
| Thư công việc | Bình thường | 300 | Dễ |
| Quảng cáo | Thư rác | 120 | Dễ |
| Bản tin | Bình thường | 160 | Khó |
| Lừa đảo | Thư rác | 80 | Khó |

Tọa độ màn hình: x = số liên kết (0~12), y (lên trên) = số ký tự ÷ 700, z = số dấu chấm than (0~12).

## Phần (phần 0 truyện tranh + 10 phần, 40 câu thoại)

| # | Phần | Cảnh |
|---|---|---|
| 0 | Tình huống qua truyện tranh | Truyện tranh 4 khung → phong bì thành điểm và lưới tọa độ lớn lên |
| 1 | Mở đầu: kết quả trước đã | **3D** đám mây 660 điểm, mặt phân định, con số chính |
| 2 | Nhân, cộng, sai thì sửa (perceptron) | **3D** bức tường phân định trên sàn xoay mỗi lần thư sai (14 lần) |
| 3 | Khi một đường thẳng không đủ | **3D** email khó quấn nhau trên sàn, số sai theo từng vòng |
| 4 | Phải bẻ cong mới chồng được (hàm kích hoạt) | Đường cong sigmoid·ReLU, bốn trường hợp XOR |
| 5 | Đo độ sai và đi xuống (chi phí · hạ gradient) | **3D** quả bóng lăn trên bát chi phí, bước 0.5 / 0.05 |
| 6 | Trục thứ ba và căn chỉnh thang đo (chuẩn hóa) | **3D** thư nâng theo số ký tự, chi phí số gốc và chuẩn hóa, mặt phân định |
| 7 | Học tốt chưa? | Cột tỉ lệ đúng với email chưa từng thấy |
| 8 | Niên biểu | **3D** niên biểu dạng cột |
| 9 | Mã và kết quả | Bảng kết quả, làm sáng dòng mã |
| 10 | Tổng kết và cái giá | **3D** quay về đám mây điểm và mặt phân định |

Kết thúc: giấy màu pixel, 6 thẻ kết quả, Haru·AbaBot·Ruồi giấm lần lượt chào (màn hình AbaBot chuyển xanh).

## Thư mục

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Làm lại

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Nguồn

- Bản gốc: Ahn Sangsun, "Mạng nơ-ron học bằng cách sai", CC BY-NC 4.0
- Niên biểu: Cauchy 1847 (hạ gradient) · Rosenblatt 1958 (perceptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (lan truyền ngược) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Hình: bộ nhân vật [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

Giấy phép: CC BY-NC 4.0 — Ahn Sangsun, "Phòng thí nghiệm 3D của trợ lý Haru TẬP 11 AbaBot học bằng cách sai"

---

<a id="zh"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

# 助手哈鲁的三维实验室 · EP.11 — 边错边学的算盘宝

> 把 660 封邮件标到（链接、字数、感叹号）空间里，看只会判错的算盘宝如何 **相乘 · 计算误差 · 对齐刻度** 地学习。
> 原作：安尚善，《神经网络边错边学》交互解读第6篇（[原作页面](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)）——用同样的模拟邮件，把核心的第1~4篇按哈鲁版本重新计算。

- 页面：`index.html`（GitHub Pages，单文件）
- 角色：助手哈鲁 · 算盘宝（学习邮件分类的机器人，获得表扬时屏幕变绿）· 果蝇研究员（负责质疑）· 博士（提示）
- 问题：**只会判错的算盘宝，能否只靠判错的邮件学会分拣垃圾邮件？**
- 二层实验台：(22, 0, 10) · 专用全息 `perceptron`

## 语言

本系列有韩文原版和 6 个外语版本可以阅读。

- 选择方法：在页面顶部菜单的 🌐 语言选择框或右下角的 🌐 横幅中选择。所选语言会保存在浏览器中。
- 自动切换：首次进入韩文页面时，如果浏览器语言是支持的语言，会自动切换到对应语言版。通过译本地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，可直接以该语言打开。
- 语言版文件名为 `名称.语言代码.html`。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接查看 |
|---|---|---|
| 한국어 | `index.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 核心数字（以未见过的邮件为准）

| 核心数字 | 页面数值 | 复现代码原始值 |
|---|---|---|
| 简单邮件（业务 vs 广告垃圾）· 感知机 | **1.000** | 1.0（修正 14 次，3 轮，基准线 0.714，测试 105 封） |
| 难邮件（新闻 vs 钓鱼）· 地面两条轴 → 三条轴 + 标准化 | **0.683 → 0.983** | 0.683 → 0.983（基准线 0.667，测试 60 封） |
| 步长 1 · 200 步后的损失 · 原始数字 → 标准化 | **9.210 → 0.136** | 9.21 → 0.136 |

其他数值：难邮件地面两条轴感知机 0.667（第100轮判错 72 封）· 原始数字步长 0.000001 损失 0.476 · 测试 0.667 · 标准化步长 0.000001 损失 0.693 · 测试 0.967 · 损失碗（b = 0）起点 2.209 → 步长 0.5 走 60 步 0.068 / 步长 0.05 0.489 · XOR 无弯折 3/4，两个 ReLU 4/4

## 数据

`data/mails.csv` —— 原作的 **模拟邮件 660 封**（numpy seed 0，并非真实邮件）。划分直接使用 CSV 中的 `split` 列（每类邮件的四分之一作为测试）。

| 类别 | 标签 | 封 | 数据集 |
|---|---|---|---|
| 业务邮件 | 正常 | 300 | 简单 |
| 广告垃圾邮件 | 垃圾 | 120 | 简单 |
| 新闻邮件 | 正常 | 160 | 难 |
| 钓鱼垃圾邮件 | 垃圾 | 80 | 难 |

画面坐标：x = 链接数（0~12），y（上）= 字数 ÷ 700，z = 感叹号数（0~12）。

## 章节（第0张漫画 + 10 个，台词 40 句）

| # | 章节 | 场景 |
|---|---|---|
| 0 | 漫画看情境 | 漫画 4 张 → 信封变成点，坐标网格生长 |
| 1 | 开场：先看边错边学的结果 | **3D** 660 封邮件点云、判定面、核心数字 |
| 2 | 相乘、相加，判错就修正（感知机） | **3D** 地面上的判定墙随判错的邮件转动（第14次） |
| 3 | 一条线不够的时候 | **3D** 地面上缠在一起的难邮件，每轮判错的数量 |
| 4 | 要弯折才能叠加（激活函数） | Sigmoid · ReLU 曲线，XOR 四种情况 |
| 5 | 衡量错得多少，然后向下走（损失 · 梯度下降） | **3D** 在损失碗上滚动的小球，步长 0.5 / 0.05 |
| 6 | 第三条轴和刻度对齐（正则化） | **3D** 按字数抬起的邮件，原始数字与标准化的损失对比，判定面 |
| 7 | 真的学会了吗？ | 用未见过的邮件测得的正确率条形图 |
| 8 | 年表 | **3D** 柱状年表 |
| 9 | 代码与结果 | 结果表，代码行高亮 |
| 10 | 总结与代价 | **3D** 回到点云与判定面 |

结束事件：像素彩纸，6 张结果卡片，哈鲁、算盘宝、果蝇依次打招呼（算盘宝的屏幕变绿）。

## 文件夹

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## 重新生成

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## 出处

- 原作：安尚善，《神经网络边错边学》，CC BY-NC 4.0
- 年表：Cauchy 1847（梯度下降）· Rosenblatt 1958（感知机）· Minsky & Papert 1969（Perceptrons）· Rumelhart, Hinton & Williams 1986（反向传播）· Ioffe & Szegedy 2015（Batch Normalization, arXiv:1502.03167）
- 图像：角色包 [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

许可：CC BY-NC 4.0 —— 安尚善，《助手哈鲁的三维实验室 EP.11 边错边学的算盘宝》

---

<a id="en"></a>

# Assistant Haru's 3D Lab · EP.11 — AbaBot Learns by Getting It Wrong

> Plot 660 emails in a (links, character count, exclamation marks) space, and watch AbaBot, who kept getting spam wrong, learn by **multiplying, measuring its mistakes, and calibrating its scales**.
> Original: Ahn Sangsun, "Neural Nets Learn by Getting It Wrong" interactive commentary Part 6 ([original page](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)). Core Parts 1–4 are recomputed in the Haru version on the same fictional emails.

- Page: `index.html` (GitHub Pages, a single file)
- Cast: Assistant Haru · AbaBot (the mail-sorting robot that learns; its screen turns green when praised) · Fruit Fly Researcher (the skeptic) · Doctor (hints)
- Question: **Can AbaBot, who only got things wrong, learn to sort spam from the mails it got wrong?**
- Second-floor lab bench: (22, 0, 10) · dedicated hologram `perceptron`

## Language

This series is available in the original Korean and six foreign-language editions.

- To choose: use the 🌐 language selector in the top menu, or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Automatic switch: on first visiting the Korean page, if the browser language is supported, you're moved to that language edition. Opening a translated address opens it as is.
- Append `?lang=en` (or similar) to the address to open it in that language right away.
- Language edition files are named `name.languagecode.html`.

<!-- i18n:langtable -->
| Language | File name | View |
|---|---|---|
| 한국어 | `index.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Key numbers (on unseen emails)

| Key number | On-screen value | Original value in reproduction code |
|---|---|---|
| Easy emails (work vs ad spam) · perceptron | **1.000** | 1.0 (14 fixes, 3 rounds, baseline 0.714, test 105 mails) |
| Hard emails (newsletter vs phishing) · two floor axes → three axes + standardization | **0.683 → 0.983** | 0.683 → 0.983 (baseline 0.667, test 60 mails) |
| Step size 1 · cost after 200 steps · raw numbers → standardized | **9.210 → 0.136** | 9.21 → 0.136 |

Other values: hard emails, two-floor-axis perceptron 0.667 (72 mails wrong at round 100) · raw numbers, step size 0.000001, cost 0.476, test 0.667 · standardized, step size 0.000001, cost 0.693, test 0.967 · cost bowl (b = 0) start 2.209 → step size 0.5, 60 steps 0.068 / step size 0.05 0.489 · XOR without bend 3/4, two ReLUs 4/4

## Data

`data/mails.csv` — the **fictional 660 emails** from the original (numpy seed 0, not real emails). For the split, we use the `split` column in the CSV as is (a quarter of each mail type goes to the test set).

| Type | Label | mails | Set |
|---|---|---|---|
| Work email | Normal | 300 | Easy |
| Ad spam | Spam | 120 | Easy |
| Newsletter | Normal | 160 | Hard |
| Phishing spam | Spam | 80 | Hard |

Screen coordinates: x = link count (0–12), y (up) = character count ÷ 700, z = exclamation mark count (0–12).

## Parts (comic 0 + 10, 40 lines)

| # | Part | Scene |
|---|---|---|
| 0 | The situation in comic form | Four comic panels → envelopes become points and the coordinate grid grows |
| 1 | Intro: the results first, learned by getting it wrong | **3D** point cloud of 660 emails, decision plane, key numbers |
| 2 | Multiply, add, and fix mistakes (perceptron) | **3D** the decision wall on the floor plane turns with each wrong mail (14 times) |
| 3 | When one line isn't enough | **3D** hard emails tangled on the floor, wrong count per round |
| 4 | It has to bend to stack up (activation function) | Sigmoid and ReLU curves, the four XOR cases |
| 5 | Measure how wrong you are and go downhill (cost · gradient descent) | **3D** a ball rolling over the cost bowl, step sizes 0.5 / 0.05 |
| 6 | Calibrating the third axis and the scales (regularization) | **3D** emails lifted by character count, raw vs standardized cost, decision plane |
| 7 | Did it really learn? | Bar chart of the share correct on unseen emails |
| 8 | Timeline | **3D** bar timeline |
| 9 | Code and results | Results table, code lines highlighted |
| 10 | Summary and the price | **3D** back to the point cloud and decision plane |

Ending event: pixel confetti, six result cards, and Haru, AbaBot, and the Fruit Fly Researcher greet you in turn (AbaBot's screen is green).

## Folder

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Rebuild

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Sources

- Original: Ahn Sangsun, "Neural Nets Learn by Getting It Wrong," CC BY-NC 4.0
- Timeline: Cauchy 1847 (gradient descent) · Rosenblatt 1958 (perceptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (backpropagation) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Art: character pack [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

License: CC BY-NC 4.0 — Ahn Sangsun, "Haru's 3D Lab EP.11 AbaBot Learns by Getting It Wrong"

---

<a id="zh"></a>

# 助手哈鲁的三维实验室 · EP.11 — 边错边学的算盘宝

> 把 660 封邮件标到（链接、字数、感叹号）空间里，看只会判错的算盘宝如何 **相乘 · 计算误差 · 对齐刻度** 地学习。
> 原作：安尚善，《神经网络边错边学》交互解读第6篇（[原作页面](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)）——用同样的模拟邮件，把核心的第1~4篇按哈鲁版本重新计算。

- 页面：`index.html`（GitHub Pages，单文件）
- 角色：助手哈鲁 · 算盘宝（学习邮件分类的机器人，获得表扬时屏幕变绿）· 果蝇研究员（负责质疑）· 博士（提示）
- 问题：**只会判错的算盘宝，能否只靠判错的邮件学会分拣垃圾邮件？**
- 二层实验台：(22, 0, 10) · 专用全息 `perceptron`

## 语言

本系列有韩文原版和 6 个外语版本可以阅读。

- 选择方法：在页面顶部菜单的 🌐 语言选择框或右下角的 🌐 横幅中选择。所选语言会保存在浏览器中。
- 自动切换：首次进入韩文页面时，如果浏览器语言是支持的语言，会自动切换到对应语言版。通过译本地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，可直接以该语言打开。
- 语言版文件名为 `名称.语言代码.html`。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接查看 |
|---|---|---|
| 한국어 | `index.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 核心数字（以未见过的邮件为准）

| 核心数字 | 页面数值 | 复现代码原始值 |
|---|---|---|
| 简单邮件（业务 vs 广告垃圾）· 感知机 | **1.000** | 1.0（修正 14 次，3 轮，基准线 0.714，测试 105 封） |
| 难邮件（新闻 vs 钓鱼）· 地面两条轴 → 三条轴 + 标准化 | **0.683 → 0.983** | 0.683 → 0.983（基准线 0.667，测试 60 封） |
| 步长 1 · 200 步后的损失 · 原始数字 → 标准化 | **9.210 → 0.136** | 9.21 → 0.136 |

其他数值：难邮件地面两条轴感知机 0.667（第100轮判错 72 封）· 原始数字步长 0.000001 损失 0.476 · 测试 0.667 · 标准化步长 0.000001 损失 0.693 · 测试 0.967 · 损失碗（b = 0）起点 2.209 → 步长 0.5 走 60 步 0.068 / 步长 0.05 0.489 · XOR 无弯折 3/4，两个 ReLU 4/4

## 数据

`data/mails.csv` —— 原作的 **模拟邮件 660 封**（numpy seed 0，并非真实邮件）。划分直接使用 CSV 中的 `split` 列（每类邮件的四分之一作为测试）。

| 类别 | 标签 | 封 | 数据集 |
|---|---|---|---|
| 业务邮件 | 正常 | 300 | 简单 |
| 广告垃圾邮件 | 垃圾 | 120 | 简单 |
| 新闻邮件 | 正常 | 160 | 难 |
| 钓鱼垃圾邮件 | 垃圾 | 80 | 难 |

画面坐标：x = 链接数（0~12），y（上）= 字数 ÷ 700，z = 感叹号数（0~12）。

## 章节（第0张漫画 + 10 个，台词 40 句）

| # | 章节 | 场景 |
|---|---|---|
| 0 | 漫画看情境 | 漫画 4 张 → 信封变成点，坐标网格生长 |
| 1 | 开场：先看边错边学的结果 | **3D** 660 封邮件点云、判定面、核心数字 |
| 2 | 相乘、相加，判错就修正（感知机） | **3D** 地面上的判定墙随判错的邮件转动（第14次） |
| 3 | 一条线不够的时候 | **3D** 地面上缠在一起的难邮件，每轮判错的数量 |
| 4 | 要弯折才能叠加（激活函数） | Sigmoid · ReLU 曲线，XOR 四种情况 |
| 5 | 衡量错得多少，然后向下走（损失 · 梯度下降） | **3D** 在损失碗上滚动的小球，步长 0.5 / 0.05 |
| 6 | 第三条轴和刻度对齐（正则化） | **3D** 按字数抬起的邮件，原始数字与标准化的损失对比，判定面 |
| 7 | 真的学会了吗？ | 用未见过的邮件测得的正确率条形图 |
| 8 | 年表 | **3D** 柱状年表 |
| 9 | 代码与结果 | 结果表，代码行高亮 |
| 10 | 总结与代价 | **3D** 回到点云与判定面 |

结束事件：像素彩纸，6 张结果卡片，哈鲁、算盘宝、果蝇依次打招呼（算盘宝的屏幕变绿）。

## 文件夹

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## 重新生成

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## 出处

- 原作：安尚善，《神经网络边错边学》，CC BY-NC 4.0
- 年表：Cauchy 1847（梯度下降）· Rosenblatt 1958（感知机）· Minsky & Papert 1969（Perceptrons）· Rumelhart, Hinton & Williams 1986（反向传播）· Ioffe & Szegedy 2015（Batch Normalization, arXiv:1502.03167）
- 图像：角色包 [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

许可：CC BY-NC 4.0 —— 安尚善，《助手哈鲁的三维实验室 EP.11 边错边学的算盘宝》

---

<a id="ja"></a>

# 助手ハルの3次元実験室 · EP.11 — 間違えながら学ぶアバボット

> メール660通を（リンク数、文字数、感嘆符）の空間に打ち込み、スパムを仕分けては間違えてばかりいたアバボットが、**掛けて・間違えた分だけ測って・目盛りを合わせながら** 学んでいく過程をご覧ください。
> 原作：アン・サンソン「ニューラルネットワークは間違えながら学ぶ」インタラクティブ解説6話（[原作ページ](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)）— 同じ仮想メールでコアの1〜4話をハル版として計算し直しました。

- ページ：`index.html`（GitHub Pages、ファイル1つ）
- 登場人物：助手ハル · アバボット（間違えながら学ぶメール仕分けロボ、褒められると画面が緑）· ショウジョウバエ研究員（疑い担当）· 博士（ヒント）
- 問い：**間違えてばかりのアバボットは、間違えたメールだけを見てスパムの仕分けを学べるのか？**
- 2階の実験台：(22, 0, 10) · 専用ホログラム `perceptron`

## 言語

このシリーズは韓国語の原本と外国語版6種で見ることができます。

- 選び方：画面最上部のメニューにある🌐言語選択ボックス、または右下の🌐バナーから選びます。選んだ言語はブラウザに記憶されます。
- 自動切り替え：韓国語ページに初めて来たとき、ブラウザの言語が対応言語であればその言語版へ移ります。翻訳版のアドレスで開いた場合はそのまま開きます。
- アドレスの末尾に `?lang=en` のように付けると、その言語で直接開きます。
- 言語版ファイルは `名前.言語コード.html` の形式です。

<!-- i18n:langtable -->
| 言語 | ファイル名 | 直接見る |
|---|---|---|
| 한국어 | `index.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 主要な数字（初めて見るメールでの値）

| 主要な数字 | 画面の値 | 再現コードの元の値 |
|---|---|---|
| 簡単なメール（業務 vs 広告スパム）· パーセプトロン | **1.000** | 1.0（14回修正、3周、基準線 0.714、テスト105通） |
| 難しいメール（ニュースレター vs 詐欺）· 二つの軸 → 三つの軸 + 標準化 | **0.683 → 0.983** | 0.683 → 0.983（基準線 0.667、テスト60通） |
| 歩幅1 · 200歩後の損失 · 元の数字 → 標準化 | **9.210 → 0.136** | 9.21 → 0.136 |

その他の値：難しいメール・床の二つの軸パーセプトロン 0.667（100周目に72通を間違え）· 元の数字 歩幅0.000001 損失 0.476・テスト 0.667 · 標準化 歩幅0.000001 損失 0.693・テスト 0.967 · 損失の器（b = 0）出発 2.209 → 歩幅0.5 60歩 0.068 / 歩幅0.05 0.489 · XOR 折れ目なし 3/4、ReLU二つ 4/4

## データ

`data/mails.csv` — 原作の**仮想メール660通**（numpy seed 0、実際のメールではありません）。分割はCSVの `split` 列（メールの種類ごとに4分の1をテストに）をそのまま使います。

| 種類 | 正解 | 通 | セット |
|---|---|---|---|
| 業務メール | 正常 | 300 | 簡単 |
| 広告スパム | スパム | 120 | 簡単 |
| ニュースレター | 正常 | 160 | 難しい |
| 詐欺スパム | スパム | 80 | 難しい |

画面の座標：x = リンク数（0〜12）、y（上）= 文字数 ÷ 700、z = 感嘆符の数（0〜12）。

## パート（0番のまんが + 10個、せりふ40個）

| # | パート | 場面 |
|---|---|---|
| 0 | まんがで見る状況 | まんが4コマ → 封筒が点になり、座標の格子が育つ |
| 1 | 導入：間違えながら学んだ結果から | **3D** メール660通の点群、判定面、主要な数字 |
| 2 | 掛けて、足して、間違えたら直す（パーセプトロン） | **3D** 床の判定壁が間違えたメールごとに回る（14回） |
| 3 | 線一本ではうまくいかないとき | **3D** 床で絡み合った難しいメール、周回ごとの間違いの数 |
| 4 | 折れてこそ積み重なる（活性化関数） | シグモイド・ReLUの曲線、XORの四つの場合 |
| 5 | どれだけ間違えたかを測って降りていく（損失・勾配降下） | **3D** 損失の器の上を転がるボール、歩幅0.5 / 0.05 |
| 6 | 三つ目の軸と目盛り合わせ（正則化） | **3D** 文字数の高さに持ち上げたメール、元の数字 vs 標準化の損失、判定面 |
| 7 | ちゃんと学べたでしょうか？ | 初めて見るメールでの正解率の棒グラフ |
| 8 | 年表 | **3D** 棒の年表 |
| 9 | コードと結果 | 結果の表、コード行のハイライト |
| 10 | まとめと代償 | **3D** 点群と判定面に戻る |

エンディングイベント：ドット絵の紙吹雪、結果カード6枚、ハル・アバボット・ショウジョウバエが順番にあいさつ（アバボットの画面は緑）。

## フォルダ

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## 作り直す

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## 出典

- 原作：アン・サンソン「ニューラルネットワークは間違えながら学ぶ」、CC BY-NC 4.0
- 年表：Cauchy 1847（勾配降下）· Rosenblatt 1958（パーセプトロン）· Minsky & Papert 1969（Perceptrons）· Rumelhart, Hinton & Williams 1986（誤差逆伝播）· Ioffe & Szegedy 2015（Batch Normalization, arXiv:1502.03167）
- 絵：キャラクターパック [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

ライセンス：CC BY-NC 4.0 — アン・サンソン「助手ハルの3次元実験室 EP.11 間違えながら学ぶアバボット」

---

<a id="uz"></a>

# Yordamchi Haruning 3 o‘lchovli laboratoriyasi · EP.11 — Xato qilib o‘rganadigan AbaBot

> 660 ta xatni (havola, belgilar soni, undov) fazoga joylaysiz va spamni ajratishda xato qilib turgan AbaBot **ko‘paytiradi · xatoni o‘lchaydi · o‘lchovlarni tenglashtiradi** — shu jarayonni kuzatasiz.
> Asl muallif: Ahn Sangsun, «Neyron tarmoq xato qilib o‘rganadi» interaktiv sharhi 6-qism ([asl sahifa](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)) — o‘sha soxta xatlar bilan 1–4-qismlar Haru versiyasida qayta hisoblangan.

- Sahifa: `index.html` (GitHub Pages, bitta fayl)
- Ishtirokchilar: Yordamchi Haru · AbaBot (o‘rganayotgan xat tasniflash roboti, maqtalsa ekrani yashil) · Meva pashshasi tadqiqotchisi (shubha) · Doktor (maslahat)
- Savol: **faqat xato qilib turgan AbaBot, xatoli xatlarga qarab spam ajratishni o‘rgana oladimi?**
- 2-qavat tajriba stoli: (22, 0, 10) · maxsus golограмма `perceptron`

## Til

Bu seriyani koreys asl nusxasi va 6 ta tarjimada ko‘rish mumkin.

- Tanlash: sahifaning yuqori menyusidagi 🌐 til tanlovi yoki o‘ng pastdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik o‘tish: koreys sahifasiga birinchi marta kirganda, brauzer tili qo‘llab-quvvatlanadigan bo‘lsa, o‘sha tildagi versiyaga o‘tiladi. Tarjima manzili orqali kirilsa, o‘sha holda ochiladi.
- Manzil oxiriga `?lang=en` kabi qo‘shsangiz, o‘sha tilda to‘g‘ridan-to‘g‘ri ochiladi.
- Tarjima fayllari `nom.tilkodi.html` ko‘rinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Ochish |
|---|---|---|
| 한국어 | `index.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Asosiy raqamlar (ko‘rilmagan xatlar bo‘yicha)

| Asosiy raqamlar | Ekrandagi qiymat | Kodda asl qiymat |
|---|---|---|
| Oson xatlar (ish va reklama spam) · perseptron | **1.000** | 1.0 (14 tuzatish, 3 aylanish, asos 0.714, test 105 ta) |
| Qiyin xatlar (yangiliklar va fishing) · ikki o‘qdan uch o‘q + standartlashtirish | **0.683 → 0.983** | 0.683 → 0.983 (asos 0.667, test 60 ta) |
| Qadam 1 · 200 qadamdan keyin xarajat · asl raqamlar → standartlashtirish | **9.210 → 0.136** | 9.21 → 0.136 |

Boshqa qiymatlar: qiyin xatlar, ikki o‘q perseptron 0.667 (100-aylanishda 72 ta xato) · asl raqamlar qadam 0.000001 xarajat 0.476, test 0.667 · standartlashtirish qadam 0.000001 xarajat 0.693, test 0.967 · xarajat idishi (b = 0) boshlang‘ich 2.209 → qadam 0.5, 60 qadam 0.068 / qadam 0.05 0.489 · XOR bukilishsiz 3/4, ikki ReLU 4/4

## Maʼlumot

`data/mails.csv` — asl muallifning **660 ta soxta xati** (numpy seed 0, haqiqiy xatlar emas). Bo‘lish CSV dagi `split` ustunidan olinadi (xat turining har biridan to‘rtdan biri test uchun).

| Tur | Javob | ta | To‘plam |
|---|---|---|---|
| Ish xatlari | Normal | 300 | Oson |
| Reklama spam | Spam | 120 | Oson |
| Yangiliklar | Normal | 160 | Qiyin |
| Fishing spam | Spam | 80 | Qiyin |

Ekran koordinatasi: x = havolalar soni (0–12), y (yuqori) = belgilar soni ÷ 700, z = undov belgilari soni (0–12).

## Qismlar (0-komiks + 10 ta, 40 ta replika)

| # | Qism | Sahna |
|---|---|---|
| 0 | Komiksda vaziyat | 4 kadrli komiks → xatlar nuqtaga aylanadi, koordinata to‘ri o‘sadi |
| 1 | Kirish: avval xato qilib o‘rganish natijasi | **3D** 660 xatning nuqtalar bulutti, qaror tekisligi, asosiy raqamlar |
| 2 | Ko‘paytir, qo‘sh, xato bo‘lsa tuzat (perseptron) | **3D** Poldagi qaror devori har bir xato xatda buriladi (14 marta) |
| 3 | Bitta chiziq yetmaganda | **3D** Poldagi chigallashgan qiyin xatlar, aylanishdagi xatolar soni |
| 4 | Bukilsa to‘planadi (faollashtirish funksiyasi) | Sigmoid va ReLU egri chiziqlari, XOR to‘rt holati |
| 5 | Qancha xato qilganini o‘lchab pastga tushamiz (xarajat · gradiyent tushish) | **3D** Xarajat idishi ustida dumalaydigan to‘p, qadam 0.5 / 0.05 |
| 6 | Uchinchi o‘q va o‘lchovlarni tenglashtirish (normallashtirish) | **3D** Belgilar balandligida ko‘tarilgan xatlar, asl raqamlar va standartlashtirish xarajatlari, qaror tekisligi |
| 7 | Haqiqatan o‘rgandimmi? | Ko‘rilmagan xatlardagi to‘g‘ri topish ulushi ustunlari |
| 8 | Xronologiya | **3D** Ustunli xronologiya |
| 9 | Kod va natija | Natija jadvali, kod qatorlarini ajratish |
| 10 | Xulosa va narx | **3D** Nuqtalar bulutti va qaror tekisligiga qaytish |

Oxirgi hodisa: piksel qog‘oz parchalari, 6 ta natija kartasi, Haru, AbaBot va Meva pashshasi navbat bilan xayrlashadi (AbaBot ekrani yashil).

## Papka

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Qayta yaratish

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Manba

- Asl muallif: Ahn Sangsun, «Neyron tarmoq xato qilib o‘rganadi», CC BY-NC 4.0
- Xronologiya: Cauchy 1847 (gradiyent tushish) · Rosenblatt 1958 (perseptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (teskari tarqalish) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Rasmlar: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) belgilar to‘plami

Litsenziya: CC BY-NC 4.0 — Ahn Sangsun, «Yordamchi Haruning 3 o‘lchovli laboratoriyasi EP.11 Xato qilib o‘rganadigan AbaBot»

---

<a id="ru"></a>

# Трёхмерная лаборатория Хару · эпизод 11 — АбаБот учится на своих ошибках

> Наносим 660 писем в пространство (ссылки, число знаков, восклицательные знаки) и смотрим, как АбаБот, который поначалу только ошибался при разделении спама, **перемножает, считает ошибку и выравнивает масштаб**.
> Оригинал: Ан Сангсун, «Нейросеть учится на своих ошибках», интерактивный разбор, часть 6 ([страница оригинала](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)). Части 1–4 пересчитаны на тех же вымышленных письмах в версии Хару.

- Страница: `index.html` (GitHub Pages, один файл)
- Персонажи: ассистентка Хару · АбаБот (ученик-классификатор писем, зелёный экран при похвале) · Исследователь-дрозофила (сомнения) · Доктор (подсказки)
- Вопрос: **сможет ли АбаБот, который только ошибался, научиться разделять спам по ошибочным письмам?**
- Опытный стенд 2 этажа: (22, 0, 10) · отдельная голограмма `perceptron`

## Язык

Этот цикл доступен на корейском оригинале и на шести языках перевода.

- Как выбрать: в верхнем меню выберите язык в поле 🌐 или в баннере 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, страница перейдёт на соответствующую языковую версию. Адрес перевода открывается как есть.
- Чтобы открыть сразу на нужном языке, добавьте к адресу `?lang=en` (или другой код).
- Файлы языковых версий называются `имя.код_языка.html`.

<!-- i18n:langtable -->
| Язык | Файл | Открыть |
|---|---|---|
| 한국어 | `index.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Ключевые числа (на новых письмах)

| Ключевое число | Значение на экране | Исходное значение в коде |
|---|---|---|
| Простые письма (рабочие против рекламного спама) · перцептрон | **1.000** | 1.0 (14 исправлений, 3 круга, базовый 0.714, 105 писем в проверке) |
| Трудные письма (рассылки против фишинга) · две оси → три оси + стандартизация | **0.683 → 0.983** | 0.683 → 0.983 (базовый 0.667, 60 писем в проверке) |
| Шаг 1 · потери через 200 шагов · исходные числа → стандартизация | **9.210 → 0.136** | 9.21 → 0.136 |

Прочие значения: трудные письма, перцептрон на двух осях 0.667 (72 ошибки на 100-м круге) · исходные числа, шаг 0.000001, потери 0.476, проверка 0.667 · стандартизация, шаг 0.000001, потери 0.693, проверка 0.967 · чаша потерь (b = 0) старт 2.209 → шаг 0.5, 60 шагов 0.068 / шаг 0.05 0.489 · XOR без изгиба 3/4, два ReLU 4/4

## данные

`data/mails.csv` — **вымышленные 660 писем** из оригинала (numpy seed 0, не настоящая почта). Разбиение берётся из столбца `split` в CSV (четверть писем каждого типа — в проверку).

| Тип | Ответ | шт. | Набор |
|---|---|---|---|
| Рабочее письмо | обычное | 300 | простые |
| Рекламный спам | спам | 120 | простые |
| Рассылка | обычное | 160 | трудные |
| Фишинговый спам | спам | 80 | трудные |

Координаты экрана: x = число ссылок (0–12), y (вверх) = число знаков ÷ 700, z = число восклицательных знаков (0–12).

## Части (комикс 0 + 10 частей, 40 реплик)

| # | Часть | Сцена |
|---|---|---|
| 0 | Ситуация в комиксе | Комикс из четырёх кадров → конверты становятся точками, сетка координат растёт |
| 1 | Вступление: сначала результат после ошибок | **3D** облако из 660 писем, плоскость решения, ключевые числа |
| 2 | Перемножаем, складываем, ошибаемся — исправляем (перцептрон) | **3D** стена решения на полу поворачивается при каждой ошибке (14 раз) |
| 3 | Когда одной линии мало | **3D** трудные письма на полу перемешаны, ошибки по кругам |
| 4 | Нужно изгибать, чтобы складывать слои (функция активации) | Кривые сигмоиды и ReLU, четыре случая XOR |
| 5 | Измеряем ошибку и спускаемся (функция потерь · градиентный спуск) | **3D** шарик катится по чаше потерь, шаги 0.5 / 0.05 |
| 6 | Третья ось и выравнивание масштаба (регуляризация) | **3D** письма, поднятые по числу знаков, потери с исходными числами и со стандартизацией, плоскость решения |
| 7 | Выучили ли? | Столбики: доля правильных на новых письмах |
| 8 | Хронология | **3D** столбчатая хронология |
| 9 | Код и результаты | Таблица итогов, подсветка строк кода |
| 10 | Итоги и цена | **3D** облако точек и плоскость решения возвращаются |

Финал: пиксельные конфетти, шесть карточек результатов, Хару, АбаБот и дрозофила прощаются по очереди (экран АбаБота зелёный).

## Папка

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Сделать заново

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Источник

- Оригинал: Ан Сангсун, «Нейросеть учится на своих ошибках», CC BY-NC 4.0
- Хронология: Cauchy 1847 (градиентный спуск) · Rosenblatt 1958 (перцептрон) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (обратное распространение) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Рисунки: набор персонажей [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

Лицензия: CC BY-NC 4.0 — Ан Сангсун, «Трёхмерная лаборатория Хару, эпизод 11: АбаБот учится на своих ошибках»

---

<a id="vi"></a>

# Phòng thí nghiệm 3D của trợ lý Haru · TẬP 11 — AbaBot học bằng cách sai

> Chấm 660 email lên không gian (số liên kết, số ký tự, số dấu chấm than), xem AbaBot — vốn chỉ biết sai — học dần bằng **cách nhân, đo độ sai theo mức sai và căn chỉnh thang đo**.
> Bản gốc: Ahn Sangsun, "Mạng nơ-ron học bằng cách sai" giải thích tương tác tập 6 ([trang gốc](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)) — dùng cùng email giả để tính lại phần 1–4 theo phiên bản Haru.

- Trang: `index.html` (GitHub Pages, một tệp)
- Nhân vật: trợ lý Haru · AbaBot (robot phân loại thư đang học, màn hình chuyển xanh khi được khen) · Nhà nghiên cứu Ruồi giấm (phụ trách hoài nghi) · Tiến sĩ (gợi ý)
- Câu hỏi: **AbaBot chỉ biết sai, liệu có học phân loại thư thật không?**
- Bàn thí nghiệm tầng 2: (22, 0, 10) · hologram riêng `perceptron`

## Ngôn ngữ

Loạt bài này có bản gốc tiếng Hàn và 6 bản dịch.

- Cách chọn: chọn trong ô 🌐 ngôn ngữ trên thanh menu cùng cùng, hoặc trên banner 🌐 góc dưới bên phải. Ngôn ngữ đã chọn được trình duyệt ghi nhớ.
- Tự chuyển: khi vào trang tiếng Hàn lần đầu, nếu ngôn ngữ trình duyệt được hỗ trợ thì tự chuyển sang bản ngôn ngữ đó. Vào bằng địa chỉ bản dịch thì mở đúng bản đó.
- Thêm `?lang=en` vào cuối địa chỉ để mở thẳng bằng ngôn ngữ đó.
- Tệp bản ngôn ngữ có dạng `tên.mãngônngữ.html`.

<!-- i18n:langtable -->
| Ngôn ngữ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Các con số chính (theo email chưa từng thấy)

| Con số chính | Giá trị trên màn hình | Giá trị gốc khi tái tạo mã |
|---|---|---|
| Email dễ (công việc và quảng cáo) · perceptron | **1.000** | 1.0 (sửa 14 lần, 3 vòng, đường cơ sở 0.714, kiểm tra 105 thư) |
| Email khó (bản tin và lừa đảo) · hai trục sàn → ba trục + chuẩn hóa | **0.683 → 0.983** | 0.683 → 0.983 (đường cơ sở 0.667, kiểm tra 60 thư) |
| Bước 1 · chi phí sau 200 bước · số gốc → chuẩn hóa | **9.210 → 0.136** | 9.21 → 0.136 |

Giá trị khác: email khó hai trục sàn perceptron 0.667 (vòng 100 còn sai 72 thư) · số gốc bước 0.000001 chi phí 0.476 · kiểm tra 0.667 · chuẩn hóa bước 0.000001 chi phí 0.693 · kiểm tra 0.967 · bát chi phí (b = 0) xuất phát 2.209 → bước 0.5 sau 60 bước 0.068 / bước 0.05 0.489 · XOR không gãy 3/4, hai ReLU 4/4

## Dữ liệu

`data/mails.csv` — **660 email giả** của bản gốc (numpy seed 0, không phải email thật). Chia tập dùng đúng cột `split` trong CSV (1/4 mỗi loại email dùng để kiểm tra).

| Loại | Nhãn | thư | Tập |
|---|---|---|---|
| Thư công việc | Bình thường | 300 | Dễ |
| Quảng cáo | Thư rác | 120 | Dễ |
| Bản tin | Bình thường | 160 | Khó |
| Lừa đảo | Thư rác | 80 | Khó |

Tọa độ màn hình: x = số liên kết (0~12), y (lên trên) = số ký tự ÷ 700, z = số dấu chấm than (0~12).

## Phần (phần 0 truyện tranh + 10 phần, 40 câu thoại)

| # | Phần | Cảnh |
|---|---|---|
| 0 | Tình huống qua truyện tranh | Truyện tranh 4 khung → phong bì thành điểm và lưới tọa độ lớn lên |
| 1 | Mở đầu: kết quả trước đã | **3D** đám mây 660 điểm, mặt phân định, con số chính |
| 2 | Nhân, cộng, sai thì sửa (perceptron) | **3D** bức tường phân định trên sàn xoay mỗi lần thư sai (14 lần) |
| 3 | Khi một đường thẳng không đủ | **3D** email khó quấn nhau trên sàn, số sai theo từng vòng |
| 4 | Phải bẻ cong mới chồng được (hàm kích hoạt) | Đường cong sigmoid·ReLU, bốn trường hợp XOR |
| 5 | Đo độ sai và đi xuống (chi phí · hạ gradient) | **3D** quả bóng lăn trên bát chi phí, bước 0.5 / 0.05 |
| 6 | Trục thứ ba và căn chỉnh thang đo (chuẩn hóa) | **3D** thư nâng theo số ký tự, chi phí số gốc và chuẩn hóa, mặt phân định |
| 7 | Học tốt chưa? | Cột tỉ lệ đúng với email chưa từng thấy |
| 8 | Niên biểu | **3D** niên biểu dạng cột |
| 9 | Mã và kết quả | Bảng kết quả, làm sáng dòng mã |
| 10 | Tổng kết và cái giá | **3D** quay về đám mây điểm và mặt phân định |

Kết thúc: giấy màu pixel, 6 thẻ kết quả, Haru·AbaBot·Ruồi giấm lần lượt chào (màn hình AbaBot chuyển xanh).

## Thư mục

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Làm lại

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Nguồn

- Bản gốc: Ahn Sangsun, "Mạng nơ-ron học bằng cách sai", CC BY-NC 4.0
- Niên biểu: Cauchy 1847 (hạ gradient) · Rosenblatt 1958 (perceptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (lan truyền ngược) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Hình: bộ nhân vật [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

Giấy phép: CC BY-NC 4.0 — Ahn Sangsun, "Phòng thí nghiệm 3D của trợ lý Haru TẬP 11 AbaBot học bằng cách sai"

---

<a id="ja"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

# 助手ハルの3次元実験室 · EP.11 — 間違えながら学ぶアバボット

> メール660通を（リンク数、文字数、感嘆符）の空間に打ち込み、スパムを仕分けては間違えてばかりいたアバボットが、**掛けて・間違えた分だけ測って・目盛りを合わせながら** 学んでいく過程をご覧ください。
> 原作：アン・サンソン「ニューラルネットワークは間違えながら学ぶ」インタラクティブ解説6話（[原作ページ](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)）— 同じ仮想メールでコアの1〜4話をハル版として計算し直しました。

- ページ：`index.html`（GitHub Pages、ファイル1つ）
- 登場人物：助手ハル · アバボット（間違えながら学ぶメール仕分けロボ、褒められると画面が緑）· ショウジョウバエ研究員（疑い担当）· 博士（ヒント）
- 問い：**間違えてばかりのアバボットは、間違えたメールだけを見てスパムの仕分けを学べるのか？**
- 2階の実験台：(22, 0, 10) · 専用ホログラム `perceptron`

## 言語

このシリーズは韓国語の原本と外国語版6種で見ることができます。

- 選び方：画面最上部のメニューにある🌐言語選択ボックス、または右下の🌐バナーから選びます。選んだ言語はブラウザに記憶されます。
- 自動切り替え：韓国語ページに初めて来たとき、ブラウザの言語が対応言語であればその言語版へ移ります。翻訳版のアドレスで開いた場合はそのまま開きます。
- アドレスの末尾に `?lang=en` のように付けると、その言語で直接開きます。
- 言語版ファイルは `名前.言語コード.html` の形式です。

<!-- i18n:langtable -->
| 言語 | ファイル名 | 直接見る |
|---|---|---|
| 한국어 | `index.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 主要な数字（初めて見るメールでの値）

| 主要な数字 | 画面の値 | 再現コードの元の値 |
|---|---|---|
| 簡単なメール（業務 vs 広告スパム）· パーセプトロン | **1.000** | 1.0（14回修正、3周、基準線 0.714、テスト105通） |
| 難しいメール（ニュースレター vs 詐欺）· 二つの軸 → 三つの軸 + 標準化 | **0.683 → 0.983** | 0.683 → 0.983（基準線 0.667、テスト60通） |
| 歩幅1 · 200歩後の損失 · 元の数字 → 標準化 | **9.210 → 0.136** | 9.21 → 0.136 |

その他の値：難しいメール・床の二つの軸パーセプトロン 0.667（100周目に72通を間違え）· 元の数字 歩幅0.000001 損失 0.476・テスト 0.667 · 標準化 歩幅0.000001 損失 0.693・テスト 0.967 · 損失の器（b = 0）出発 2.209 → 歩幅0.5 60歩 0.068 / 歩幅0.05 0.489 · XOR 折れ目なし 3/4、ReLU二つ 4/4

## データ

`data/mails.csv` — 原作の**仮想メール660通**（numpy seed 0、実際のメールではありません）。分割はCSVの `split` 列（メールの種類ごとに4分の1をテストに）をそのまま使います。

| 種類 | 正解 | 通 | セット |
|---|---|---|---|
| 業務メール | 正常 | 300 | 簡単 |
| 広告スパム | スパム | 120 | 簡単 |
| ニュースレター | 正常 | 160 | 難しい |
| 詐欺スパム | スパム | 80 | 難しい |

画面の座標：x = リンク数（0〜12）、y（上）= 文字数 ÷ 700、z = 感嘆符の数（0〜12）。

## パート（0番のまんが + 10個、せりふ40個）

| # | パート | 場面 |
|---|---|---|
| 0 | まんがで見る状況 | まんが4コマ → 封筒が点になり、座標の格子が育つ |
| 1 | 導入：間違えながら学んだ結果から | **3D** メール660通の点群、判定面、主要な数字 |
| 2 | 掛けて、足して、間違えたら直す（パーセプトロン） | **3D** 床の判定壁が間違えたメールごとに回る（14回） |
| 3 | 線一本ではうまくいかないとき | **3D** 床で絡み合った難しいメール、周回ごとの間違いの数 |
| 4 | 折れてこそ積み重なる（活性化関数） | シグモイド・ReLUの曲線、XORの四つの場合 |
| 5 | どれだけ間違えたかを測って降りていく（損失・勾配降下） | **3D** 損失の器の上を転がるボール、歩幅0.5 / 0.05 |
| 6 | 三つ目の軸と目盛り合わせ（正則化） | **3D** 文字数の高さに持ち上げたメール、元の数字 vs 標準化の損失、判定面 |
| 7 | ちゃんと学べたでしょうか？ | 初めて見るメールでの正解率の棒グラフ |
| 8 | 年表 | **3D** 棒の年表 |
| 9 | コードと結果 | 結果の表、コード行のハイライト |
| 10 | まとめと代償 | **3D** 点群と判定面に戻る |

エンディングイベント：ドット絵の紙吹雪、結果カード6枚、ハル・アバボット・ショウジョウバエが順番にあいさつ（アバボットの画面は緑）。

## フォルダ

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## 作り直す

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## 出典

- 原作：アン・サンソン「ニューラルネットワークは間違えながら学ぶ」、CC BY-NC 4.0
- 年表：Cauchy 1847（勾配降下）· Rosenblatt 1958（パーセプトロン）· Minsky & Papert 1969（Perceptrons）· Rumelhart, Hinton & Williams 1986（誤差逆伝播）· Ioffe & Szegedy 2015（Batch Normalization, arXiv:1502.03167）
- 絵：キャラクターパック [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

ライセンス：CC BY-NC 4.0 — アン・サンソン「助手ハルの3次元実験室 EP.11 間違えながら学ぶアバボット」

---

<a id="en"></a>

# Assistant Haru's 3D Lab · EP.11 — AbaBot Learns by Getting It Wrong

> Plot 660 emails in a (links, character count, exclamation marks) space, and watch AbaBot, who kept getting spam wrong, learn by **multiplying, measuring its mistakes, and calibrating its scales**.
> Original: Ahn Sangsun, "Neural Nets Learn by Getting It Wrong" interactive commentary Part 6 ([original page](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)). Core Parts 1–4 are recomputed in the Haru version on the same fictional emails.

- Page: `index.html` (GitHub Pages, a single file)
- Cast: Assistant Haru · AbaBot (the mail-sorting robot that learns; its screen turns green when praised) · Fruit Fly Researcher (the skeptic) · Doctor (hints)
- Question: **Can AbaBot, who only got things wrong, learn to sort spam from the mails it got wrong?**
- Second-floor lab bench: (22, 0, 10) · dedicated hologram `perceptron`

## Language

This series is available in the original Korean and six foreign-language editions.

- To choose: use the 🌐 language selector in the top menu, or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Automatic switch: on first visiting the Korean page, if the browser language is supported, you're moved to that language edition. Opening a translated address opens it as is.
- Append `?lang=en` (or similar) to the address to open it in that language right away.
- Language edition files are named `name.languagecode.html`.

<!-- i18n:langtable -->
| Language | File name | View |
|---|---|---|
| 한국어 | `index.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Key numbers (on unseen emails)

| Key number | On-screen value | Original value in reproduction code |
|---|---|---|
| Easy emails (work vs ad spam) · perceptron | **1.000** | 1.0 (14 fixes, 3 rounds, baseline 0.714, test 105 mails) |
| Hard emails (newsletter vs phishing) · two floor axes → three axes + standardization | **0.683 → 0.983** | 0.683 → 0.983 (baseline 0.667, test 60 mails) |
| Step size 1 · cost after 200 steps · raw numbers → standardized | **9.210 → 0.136** | 9.21 → 0.136 |

Other values: hard emails, two-floor-axis perceptron 0.667 (72 mails wrong at round 100) · raw numbers, step size 0.000001, cost 0.476, test 0.667 · standardized, step size 0.000001, cost 0.693, test 0.967 · cost bowl (b = 0) start 2.209 → step size 0.5, 60 steps 0.068 / step size 0.05 0.489 · XOR without bend 3/4, two ReLUs 4/4

## Data

`data/mails.csv` — the **fictional 660 emails** from the original (numpy seed 0, not real emails). For the split, we use the `split` column in the CSV as is (a quarter of each mail type goes to the test set).

| Type | Label | mails | Set |
|---|---|---|---|
| Work email | Normal | 300 | Easy |
| Ad spam | Spam | 120 | Easy |
| Newsletter | Normal | 160 | Hard |
| Phishing spam | Spam | 80 | Hard |

Screen coordinates: x = link count (0–12), y (up) = character count ÷ 700, z = exclamation mark count (0–12).

## Parts (comic 0 + 10, 40 lines)

| # | Part | Scene |
|---|---|---|
| 0 | The situation in comic form | Four comic panels → envelopes become points and the coordinate grid grows |
| 1 | Intro: the results first, learned by getting it wrong | **3D** point cloud of 660 emails, decision plane, key numbers |
| 2 | Multiply, add, and fix mistakes (perceptron) | **3D** the decision wall on the floor plane turns with each wrong mail (14 times) |
| 3 | When one line isn't enough | **3D** hard emails tangled on the floor, wrong count per round |
| 4 | It has to bend to stack up (activation function) | Sigmoid and ReLU curves, the four XOR cases |
| 5 | Measure how wrong you are and go downhill (cost · gradient descent) | **3D** a ball rolling over the cost bowl, step sizes 0.5 / 0.05 |
| 6 | Calibrating the third axis and the scales (regularization) | **3D** emails lifted by character count, raw vs standardized cost, decision plane |
| 7 | Did it really learn? | Bar chart of the share correct on unseen emails |
| 8 | Timeline | **3D** bar timeline |
| 9 | Code and results | Results table, code lines highlighted |
| 10 | Summary and the price | **3D** back to the point cloud and decision plane |

Ending event: pixel confetti, six result cards, and Haru, AbaBot, and the Fruit Fly Researcher greet you in turn (AbaBot's screen is green).

## Folder

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Rebuild

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Sources

- Original: Ahn Sangsun, "Neural Nets Learn by Getting It Wrong," CC BY-NC 4.0
- Timeline: Cauchy 1847 (gradient descent) · Rosenblatt 1958 (perceptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (backpropagation) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Art: character pack [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

License: CC BY-NC 4.0 — Ahn Sangsun, "Haru's 3D Lab EP.11 AbaBot Learns by Getting It Wrong"

---

<a id="zh"></a>

# 助手哈鲁的三维实验室 · EP.11 — 边错边学的算盘宝

> 把 660 封邮件标到（链接、字数、感叹号）空间里，看只会判错的算盘宝如何 **相乘 · 计算误差 · 对齐刻度** 地学习。
> 原作：安尚善，《神经网络边错边学》交互解读第6篇（[原作页面](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)）——用同样的模拟邮件，把核心的第1~4篇按哈鲁版本重新计算。

- 页面：`index.html`（GitHub Pages，单文件）
- 角色：助手哈鲁 · 算盘宝（学习邮件分类的机器人，获得表扬时屏幕变绿）· 果蝇研究员（负责质疑）· 博士（提示）
- 问题：**只会判错的算盘宝，能否只靠判错的邮件学会分拣垃圾邮件？**
- 二层实验台：(22, 0, 10) · 专用全息 `perceptron`

## 语言

本系列有韩文原版和 6 个外语版本可以阅读。

- 选择方法：在页面顶部菜单的 🌐 语言选择框或右下角的 🌐 横幅中选择。所选语言会保存在浏览器中。
- 自动切换：首次进入韩文页面时，如果浏览器语言是支持的语言，会自动切换到对应语言版。通过译本地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，可直接以该语言打开。
- 语言版文件名为 `名称.语言代码.html`。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接查看 |
|---|---|---|
| 한국어 | `index.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 核心数字（以未见过的邮件为准）

| 核心数字 | 页面数值 | 复现代码原始值 |
|---|---|---|
| 简单邮件（业务 vs 广告垃圾）· 感知机 | **1.000** | 1.0（修正 14 次，3 轮，基准线 0.714，测试 105 封） |
| 难邮件（新闻 vs 钓鱼）· 地面两条轴 → 三条轴 + 标准化 | **0.683 → 0.983** | 0.683 → 0.983（基准线 0.667，测试 60 封） |
| 步长 1 · 200 步后的损失 · 原始数字 → 标准化 | **9.210 → 0.136** | 9.21 → 0.136 |

其他数值：难邮件地面两条轴感知机 0.667（第100轮判错 72 封）· 原始数字步长 0.000001 损失 0.476 · 测试 0.667 · 标准化步长 0.000001 损失 0.693 · 测试 0.967 · 损失碗（b = 0）起点 2.209 → 步长 0.5 走 60 步 0.068 / 步长 0.05 0.489 · XOR 无弯折 3/4，两个 ReLU 4/4

## 数据

`data/mails.csv` —— 原作的 **模拟邮件 660 封**（numpy seed 0，并非真实邮件）。划分直接使用 CSV 中的 `split` 列（每类邮件的四分之一作为测试）。

| 类别 | 标签 | 封 | 数据集 |
|---|---|---|---|
| 业务邮件 | 正常 | 300 | 简单 |
| 广告垃圾邮件 | 垃圾 | 120 | 简单 |
| 新闻邮件 | 正常 | 160 | 难 |
| 钓鱼垃圾邮件 | 垃圾 | 80 | 难 |

画面坐标：x = 链接数（0~12），y（上）= 字数 ÷ 700，z = 感叹号数（0~12）。

## 章节（第0张漫画 + 10 个，台词 40 句）

| # | 章节 | 场景 |
|---|---|---|
| 0 | 漫画看情境 | 漫画 4 张 → 信封变成点，坐标网格生长 |
| 1 | 开场：先看边错边学的结果 | **3D** 660 封邮件点云、判定面、核心数字 |
| 2 | 相乘、相加，判错就修正（感知机） | **3D** 地面上的判定墙随判错的邮件转动（第14次） |
| 3 | 一条线不够的时候 | **3D** 地面上缠在一起的难邮件，每轮判错的数量 |
| 4 | 要弯折才能叠加（激活函数） | Sigmoid · ReLU 曲线，XOR 四种情况 |
| 5 | 衡量错得多少，然后向下走（损失 · 梯度下降） | **3D** 在损失碗上滚动的小球，步长 0.5 / 0.05 |
| 6 | 第三条轴和刻度对齐（正则化） | **3D** 按字数抬起的邮件，原始数字与标准化的损失对比，判定面 |
| 7 | 真的学会了吗？ | 用未见过的邮件测得的正确率条形图 |
| 8 | 年表 | **3D** 柱状年表 |
| 9 | 代码与结果 | 结果表，代码行高亮 |
| 10 | 总结与代价 | **3D** 回到点云与判定面 |

结束事件：像素彩纸，6 张结果卡片，哈鲁、算盘宝、果蝇依次打招呼（算盘宝的屏幕变绿）。

## 文件夹

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## 重新生成

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## 出处

- 原作：安尚善，《神经网络边错边学》，CC BY-NC 4.0
- 年表：Cauchy 1847（梯度下降）· Rosenblatt 1958（感知机）· Minsky & Papert 1969（Perceptrons）· Rumelhart, Hinton & Williams 1986（反向传播）· Ioffe & Szegedy 2015（Batch Normalization, arXiv:1502.03167）
- 图像：角色包 [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

许可：CC BY-NC 4.0 —— 安尚善，《助手哈鲁的三维实验室 EP.11 边错边学的算盘宝》

---

<a id="ja"></a>

# 助手ハルの3次元実験室 · EP.11 — 間違えながら学ぶアバボット

> メール660通を（リンク数、文字数、感嘆符）の空間に打ち込み、スパムを仕分けては間違えてばかりいたアバボットが、**掛けて・間違えた分だけ測って・目盛りを合わせながら** 学んでいく過程をご覧ください。
> 原作：アン・サンソン「ニューラルネットワークは間違えながら学ぶ」インタラクティブ解説6話（[原作ページ](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)）— 同じ仮想メールでコアの1〜4話をハル版として計算し直しました。

- ページ：`index.html`（GitHub Pages、ファイル1つ）
- 登場人物：助手ハル · アバボット（間違えながら学ぶメール仕分けロボ、褒められると画面が緑）· ショウジョウバエ研究員（疑い担当）· 博士（ヒント）
- 問い：**間違えてばかりのアバボットは、間違えたメールだけを見てスパムの仕分けを学べるのか？**
- 2階の実験台：(22, 0, 10) · 専用ホログラム `perceptron`

## 言語

このシリーズは韓国語の原本と外国語版6種で見ることができます。

- 選び方：画面最上部のメニューにある🌐言語選択ボックス、または右下の🌐バナーから選びます。選んだ言語はブラウザに記憶されます。
- 自動切り替え：韓国語ページに初めて来たとき、ブラウザの言語が対応言語であればその言語版へ移ります。翻訳版のアドレスで開いた場合はそのまま開きます。
- アドレスの末尾に `?lang=en` のように付けると、その言語で直接開きます。
- 言語版ファイルは `名前.言語コード.html` の形式です。

<!-- i18n:langtable -->
| 言語 | ファイル名 | 直接見る |
|---|---|---|
| 한국어 | `index.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 主要な数字（初めて見るメールでの値）

| 主要な数字 | 画面の値 | 再現コードの元の値 |
|---|---|---|
| 簡単なメール（業務 vs 広告スパム）· パーセプトロン | **1.000** | 1.0（14回修正、3周、基準線 0.714、テスト105通） |
| 難しいメール（ニュースレター vs 詐欺）· 二つの軸 → 三つの軸 + 標準化 | **0.683 → 0.983** | 0.683 → 0.983（基準線 0.667、テスト60通） |
| 歩幅1 · 200歩後の損失 · 元の数字 → 標準化 | **9.210 → 0.136** | 9.21 → 0.136 |

その他の値：難しいメール・床の二つの軸パーセプトロン 0.667（100周目に72通を間違え）· 元の数字 歩幅0.000001 損失 0.476・テスト 0.667 · 標準化 歩幅0.000001 損失 0.693・テスト 0.967 · 損失の器（b = 0）出発 2.209 → 歩幅0.5 60歩 0.068 / 歩幅0.05 0.489 · XOR 折れ目なし 3/4、ReLU二つ 4/4

## データ

`data/mails.csv` — 原作の**仮想メール660通**（numpy seed 0、実際のメールではありません）。分割はCSVの `split` 列（メールの種類ごとに4分の1をテストに）をそのまま使います。

| 種類 | 正解 | 通 | セット |
|---|---|---|---|
| 業務メール | 正常 | 300 | 簡単 |
| 広告スパム | スパム | 120 | 簡単 |
| ニュースレター | 正常 | 160 | 難しい |
| 詐欺スパム | スパム | 80 | 難しい |

画面の座標：x = リンク数（0〜12）、y（上）= 文字数 ÷ 700、z = 感嘆符の数（0〜12）。

## パート（0番のまんが + 10個、せりふ40個）

| # | パート | 場面 |
|---|---|---|
| 0 | まんがで見る状況 | まんが4コマ → 封筒が点になり、座標の格子が育つ |
| 1 | 導入：間違えながら学んだ結果から | **3D** メール660通の点群、判定面、主要な数字 |
| 2 | 掛けて、足して、間違えたら直す（パーセプトロン） | **3D** 床の判定壁が間違えたメールごとに回る（14回） |
| 3 | 線一本ではうまくいかないとき | **3D** 床で絡み合った難しいメール、周回ごとの間違いの数 |
| 4 | 折れてこそ積み重なる（活性化関数） | シグモイド・ReLUの曲線、XORの四つの場合 |
| 5 | どれだけ間違えたかを測って降りていく（損失・勾配降下） | **3D** 損失の器の上を転がるボール、歩幅0.5 / 0.05 |
| 6 | 三つ目の軸と目盛り合わせ（正則化） | **3D** 文字数の高さに持ち上げたメール、元の数字 vs 標準化の損失、判定面 |
| 7 | ちゃんと学べたでしょうか？ | 初めて見るメールでの正解率の棒グラフ |
| 8 | 年表 | **3D** 棒の年表 |
| 9 | コードと結果 | 結果の表、コード行のハイライト |
| 10 | まとめと代償 | **3D** 点群と判定面に戻る |

エンディングイベント：ドット絵の紙吹雪、結果カード6枚、ハル・アバボット・ショウジョウバエが順番にあいさつ（アバボットの画面は緑）。

## フォルダ

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## 作り直す

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## 出典

- 原作：アン・サンソン「ニューラルネットワークは間違えながら学ぶ」、CC BY-NC 4.0
- 年表：Cauchy 1847（勾配降下）· Rosenblatt 1958（パーセプトロン）· Minsky & Papert 1969（Perceptrons）· Rumelhart, Hinton & Williams 1986（誤差逆伝播）· Ioffe & Szegedy 2015（Batch Normalization, arXiv:1502.03167）
- 絵：キャラクターパック [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

ライセンス：CC BY-NC 4.0 — アン・サンソン「助手ハルの3次元実験室 EP.11 間違えながら学ぶアバボット」

---

<a id="uz"></a>

# Yordamchi Haruning 3 o‘lchovli laboratoriyasi · EP.11 — Xato qilib o‘rganadigan AbaBot

> 660 ta xatni (havola, belgilar soni, undov) fazoga joylaysiz va spamni ajratishda xato qilib turgan AbaBot **ko‘paytiradi · xatoni o‘lchaydi · o‘lchovlarni tenglashtiradi** — shu jarayonni kuzatasiz.
> Asl muallif: Ahn Sangsun, «Neyron tarmoq xato qilib o‘rganadi» interaktiv sharhi 6-qism ([asl sahifa](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)) — o‘sha soxta xatlar bilan 1–4-qismlar Haru versiyasida qayta hisoblangan.

- Sahifa: `index.html` (GitHub Pages, bitta fayl)
- Ishtirokchilar: Yordamchi Haru · AbaBot (o‘rganayotgan xat tasniflash roboti, maqtalsa ekrani yashil) · Meva pashshasi tadqiqotchisi (shubha) · Doktor (maslahat)
- Savol: **faqat xato qilib turgan AbaBot, xatoli xatlarga qarab spam ajratishni o‘rgana oladimi?**
- 2-qavat tajriba stoli: (22, 0, 10) · maxsus golограмма `perceptron`

## Til

Bu seriyani koreys asl nusxasi va 6 ta tarjimada ko‘rish mumkin.

- Tanlash: sahifaning yuqori menyusidagi 🌐 til tanlovi yoki o‘ng pastdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik o‘tish: koreys sahifasiga birinchi marta kirganda, brauzer tili qo‘llab-quvvatlanadigan bo‘lsa, o‘sha tildagi versiyaga o‘tiladi. Tarjima manzili orqali kirilsa, o‘sha holda ochiladi.
- Manzil oxiriga `?lang=en` kabi qo‘shsangiz, o‘sha tilda to‘g‘ridan-to‘g‘ri ochiladi.
- Tarjima fayllari `nom.tilkodi.html` ko‘rinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Ochish |
|---|---|---|
| 한국어 | `index.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Asosiy raqamlar (ko‘rilmagan xatlar bo‘yicha)

| Asosiy raqamlar | Ekrandagi qiymat | Kodda asl qiymat |
|---|---|---|
| Oson xatlar (ish va reklama spam) · perseptron | **1.000** | 1.0 (14 tuzatish, 3 aylanish, asos 0.714, test 105 ta) |
| Qiyin xatlar (yangiliklar va fishing) · ikki o‘qdan uch o‘q + standartlashtirish | **0.683 → 0.983** | 0.683 → 0.983 (asos 0.667, test 60 ta) |
| Qadam 1 · 200 qadamdan keyin xarajat · asl raqamlar → standartlashtirish | **9.210 → 0.136** | 9.21 → 0.136 |

Boshqa qiymatlar: qiyin xatlar, ikki o‘q perseptron 0.667 (100-aylanishda 72 ta xato) · asl raqamlar qadam 0.000001 xarajat 0.476, test 0.667 · standartlashtirish qadam 0.000001 xarajat 0.693, test 0.967 · xarajat idishi (b = 0) boshlang‘ich 2.209 → qadam 0.5, 60 qadam 0.068 / qadam 0.05 0.489 · XOR bukilishsiz 3/4, ikki ReLU 4/4

## Maʼlumot

`data/mails.csv` — asl muallifning **660 ta soxta xati** (numpy seed 0, haqiqiy xatlar emas). Bo‘lish CSV dagi `split` ustunidan olinadi (xat turining har biridan to‘rtdan biri test uchun).

| Tur | Javob | ta | To‘plam |
|---|---|---|---|
| Ish xatlari | Normal | 300 | Oson |
| Reklama spam | Spam | 120 | Oson |
| Yangiliklar | Normal | 160 | Qiyin |
| Fishing spam | Spam | 80 | Qiyin |

Ekran koordinatasi: x = havolalar soni (0–12), y (yuqori) = belgilar soni ÷ 700, z = undov belgilari soni (0–12).

## Qismlar (0-komiks + 10 ta, 40 ta replika)

| # | Qism | Sahna |
|---|---|---|
| 0 | Komiksda vaziyat | 4 kadrli komiks → xatlar nuqtaga aylanadi, koordinata to‘ri o‘sadi |
| 1 | Kirish: avval xato qilib o‘rganish natijasi | **3D** 660 xatning nuqtalar bulutti, qaror tekisligi, asosiy raqamlar |
| 2 | Ko‘paytir, qo‘sh, xato bo‘lsa tuzat (perseptron) | **3D** Poldagi qaror devori har bir xato xatda buriladi (14 marta) |
| 3 | Bitta chiziq yetmaganda | **3D** Poldagi chigallashgan qiyin xatlar, aylanishdagi xatolar soni |
| 4 | Bukilsa to‘planadi (faollashtirish funksiyasi) | Sigmoid va ReLU egri chiziqlari, XOR to‘rt holati |
| 5 | Qancha xato qilganini o‘lchab pastga tushamiz (xarajat · gradiyent tushish) | **3D** Xarajat idishi ustida dumalaydigan to‘p, qadam 0.5 / 0.05 |
| 6 | Uchinchi o‘q va o‘lchovlarni tenglashtirish (normallashtirish) | **3D** Belgilar balandligida ko‘tarilgan xatlar, asl raqamlar va standartlashtirish xarajatlari, qaror tekisligi |
| 7 | Haqiqatan o‘rgandimmi? | Ko‘rilmagan xatlardagi to‘g‘ri topish ulushi ustunlari |
| 8 | Xronologiya | **3D** Ustunli xronologiya |
| 9 | Kod va natija | Natija jadvali, kod qatorlarini ajratish |
| 10 | Xulosa va narx | **3D** Nuqtalar bulutti va qaror tekisligiga qaytish |

Oxirgi hodisa: piksel qog‘oz parchalari, 6 ta natija kartasi, Haru, AbaBot va Meva pashshasi navbat bilan xayrlashadi (AbaBot ekrani yashil).

## Papka

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Qayta yaratish

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Manba

- Asl muallif: Ahn Sangsun, «Neyron tarmoq xato qilib o‘rganadi», CC BY-NC 4.0
- Xronologiya: Cauchy 1847 (gradiyent tushish) · Rosenblatt 1958 (perseptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (teskari tarqalish) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Rasmlar: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) belgilar to‘plami

Litsenziya: CC BY-NC 4.0 — Ahn Sangsun, «Yordamchi Haruning 3 o‘lchovli laboratoriyasi EP.11 Xato qilib o‘rganadigan AbaBot»

---

<a id="ru"></a>

# Трёхмерная лаборатория Хару · эпизод 11 — АбаБот учится на своих ошибках

> Наносим 660 писем в пространство (ссылки, число знаков, восклицательные знаки) и смотрим, как АбаБот, который поначалу только ошибался при разделении спама, **перемножает, считает ошибку и выравнивает масштаб**.
> Оригинал: Ан Сангсун, «Нейросеть учится на своих ошибках», интерактивный разбор, часть 6 ([страница оригинала](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)). Части 1–4 пересчитаны на тех же вымышленных письмах в версии Хару.

- Страница: `index.html` (GitHub Pages, один файл)
- Персонажи: ассистентка Хару · АбаБот (ученик-классификатор писем, зелёный экран при похвале) · Исследователь-дрозофила (сомнения) · Доктор (подсказки)
- Вопрос: **сможет ли АбаБот, который только ошибался, научиться разделять спам по ошибочным письмам?**
- Опытный стенд 2 этажа: (22, 0, 10) · отдельная голограмма `perceptron`

## Язык

Этот цикл доступен на корейском оригинале и на шести языках перевода.

- Как выбрать: в верхнем меню выберите язык в поле 🌐 или в баннере 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, страница перейдёт на соответствующую языковую версию. Адрес перевода открывается как есть.
- Чтобы открыть сразу на нужном языке, добавьте к адресу `?lang=en` (или другой код).
- Файлы языковых версий называются `имя.код_языка.html`.

<!-- i18n:langtable -->
| Язык | Файл | Открыть |
|---|---|---|
| 한국어 | `index.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Ключевые числа (на новых письмах)

| Ключевое число | Значение на экране | Исходное значение в коде |
|---|---|---|
| Простые письма (рабочие против рекламного спама) · перцептрон | **1.000** | 1.0 (14 исправлений, 3 круга, базовый 0.714, 105 писем в проверке) |
| Трудные письма (рассылки против фишинга) · две оси → три оси + стандартизация | **0.683 → 0.983** | 0.683 → 0.983 (базовый 0.667, 60 писем в проверке) |
| Шаг 1 · потери через 200 шагов · исходные числа → стандартизация | **9.210 → 0.136** | 9.21 → 0.136 |

Прочие значения: трудные письма, перцептрон на двух осях 0.667 (72 ошибки на 100-м круге) · исходные числа, шаг 0.000001, потери 0.476, проверка 0.667 · стандартизация, шаг 0.000001, потери 0.693, проверка 0.967 · чаша потерь (b = 0) старт 2.209 → шаг 0.5, 60 шагов 0.068 / шаг 0.05 0.489 · XOR без изгиба 3/4, два ReLU 4/4

## данные

`data/mails.csv` — **вымышленные 660 писем** из оригинала (numpy seed 0, не настоящая почта). Разбиение берётся из столбца `split` в CSV (четверть писем каждого типа — в проверку).

| Тип | Ответ | шт. | Набор |
|---|---|---|---|
| Рабочее письмо | обычное | 300 | простые |
| Рекламный спам | спам | 120 | простые |
| Рассылка | обычное | 160 | трудные |
| Фишинговый спам | спам | 80 | трудные |

Координаты экрана: x = число ссылок (0–12), y (вверх) = число знаков ÷ 700, z = число восклицательных знаков (0–12).

## Части (комикс 0 + 10 частей, 40 реплик)

| # | Часть | Сцена |
|---|---|---|
| 0 | Ситуация в комиксе | Комикс из четырёх кадров → конверты становятся точками, сетка координат растёт |
| 1 | Вступление: сначала результат после ошибок | **3D** облако из 660 писем, плоскость решения, ключевые числа |
| 2 | Перемножаем, складываем, ошибаемся — исправляем (перцептрон) | **3D** стена решения на полу поворачивается при каждой ошибке (14 раз) |
| 3 | Когда одной линии мало | **3D** трудные письма на полу перемешаны, ошибки по кругам |
| 4 | Нужно изгибать, чтобы складывать слои (функция активации) | Кривые сигмоиды и ReLU, четыре случая XOR |
| 5 | Измеряем ошибку и спускаемся (функция потерь · градиентный спуск) | **3D** шарик катится по чаше потерь, шаги 0.5 / 0.05 |
| 6 | Третья ось и выравнивание масштаба (регуляризация) | **3D** письма, поднятые по числу знаков, потери с исходными числами и со стандартизацией, плоскость решения |
| 7 | Выучили ли? | Столбики: доля правильных на новых письмах |
| 8 | Хронология | **3D** столбчатая хронология |
| 9 | Код и результаты | Таблица итогов, подсветка строк кода |
| 10 | Итоги и цена | **3D** облако точек и плоскость решения возвращаются |

Финал: пиксельные конфетти, шесть карточек результатов, Хару, АбаБот и дрозофила прощаются по очереди (экран АбаБота зелёный).

## Папка

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Сделать заново

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Источник

- Оригинал: Ан Сангсун, «Нейросеть учится на своих ошибках», CC BY-NC 4.0
- Хронология: Cauchy 1847 (градиентный спуск) · Rosenblatt 1958 (перцептрон) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (обратное распространение) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Рисунки: набор персонажей [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

Лицензия: CC BY-NC 4.0 — Ан Сангсун, «Трёхмерная лаборатория Хару, эпизод 11: АбаБот учится на своих ошибках»

---

<a id="vi"></a>

# Phòng thí nghiệm 3D của trợ lý Haru · TẬP 11 — AbaBot học bằng cách sai

> Chấm 660 email lên không gian (số liên kết, số ký tự, số dấu chấm than), xem AbaBot — vốn chỉ biết sai — học dần bằng **cách nhân, đo độ sai theo mức sai và căn chỉnh thang đo**.
> Bản gốc: Ahn Sangsun, "Mạng nơ-ron học bằng cách sai" giải thích tương tác tập 6 ([trang gốc](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)) — dùng cùng email giả để tính lại phần 1–4 theo phiên bản Haru.

- Trang: `index.html` (GitHub Pages, một tệp)
- Nhân vật: trợ lý Haru · AbaBot (robot phân loại thư đang học, màn hình chuyển xanh khi được khen) · Nhà nghiên cứu Ruồi giấm (phụ trách hoài nghi) · Tiến sĩ (gợi ý)
- Câu hỏi: **AbaBot chỉ biết sai, liệu có học phân loại thư thật không?**
- Bàn thí nghiệm tầng 2: (22, 0, 10) · hologram riêng `perceptron`

## Ngôn ngữ

Loạt bài này có bản gốc tiếng Hàn và 6 bản dịch.

- Cách chọn: chọn trong ô 🌐 ngôn ngữ trên thanh menu cùng cùng, hoặc trên banner 🌐 góc dưới bên phải. Ngôn ngữ đã chọn được trình duyệt ghi nhớ.
- Tự chuyển: khi vào trang tiếng Hàn lần đầu, nếu ngôn ngữ trình duyệt được hỗ trợ thì tự chuyển sang bản ngôn ngữ đó. Vào bằng địa chỉ bản dịch thì mở đúng bản đó.
- Thêm `?lang=en` vào cuối địa chỉ để mở thẳng bằng ngôn ngữ đó.
- Tệp bản ngôn ngữ có dạng `tên.mãngônngữ.html`.

<!-- i18n:langtable -->
| Ngôn ngữ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Các con số chính (theo email chưa từng thấy)

| Con số chính | Giá trị trên màn hình | Giá trị gốc khi tái tạo mã |
|---|---|---|
| Email dễ (công việc và quảng cáo) · perceptron | **1.000** | 1.0 (sửa 14 lần, 3 vòng, đường cơ sở 0.714, kiểm tra 105 thư) |
| Email khó (bản tin và lừa đảo) · hai trục sàn → ba trục + chuẩn hóa | **0.683 → 0.983** | 0.683 → 0.983 (đường cơ sở 0.667, kiểm tra 60 thư) |
| Bước 1 · chi phí sau 200 bước · số gốc → chuẩn hóa | **9.210 → 0.136** | 9.21 → 0.136 |

Giá trị khác: email khó hai trục sàn perceptron 0.667 (vòng 100 còn sai 72 thư) · số gốc bước 0.000001 chi phí 0.476 · kiểm tra 0.667 · chuẩn hóa bước 0.000001 chi phí 0.693 · kiểm tra 0.967 · bát chi phí (b = 0) xuất phát 2.209 → bước 0.5 sau 60 bước 0.068 / bước 0.05 0.489 · XOR không gãy 3/4, hai ReLU 4/4

## Dữ liệu

`data/mails.csv` — **660 email giả** của bản gốc (numpy seed 0, không phải email thật). Chia tập dùng đúng cột `split` trong CSV (1/4 mỗi loại email dùng để kiểm tra).

| Loại | Nhãn | thư | Tập |
|---|---|---|---|
| Thư công việc | Bình thường | 300 | Dễ |
| Quảng cáo | Thư rác | 120 | Dễ |
| Bản tin | Bình thường | 160 | Khó |
| Lừa đảo | Thư rác | 80 | Khó |

Tọa độ màn hình: x = số liên kết (0~12), y (lên trên) = số ký tự ÷ 700, z = số dấu chấm than (0~12).

## Phần (phần 0 truyện tranh + 10 phần, 40 câu thoại)

| # | Phần | Cảnh |
|---|---|---|
| 0 | Tình huống qua truyện tranh | Truyện tranh 4 khung → phong bì thành điểm và lưới tọa độ lớn lên |
| 1 | Mở đầu: kết quả trước đã | **3D** đám mây 660 điểm, mặt phân định, con số chính |
| 2 | Nhân, cộng, sai thì sửa (perceptron) | **3D** bức tường phân định trên sàn xoay mỗi lần thư sai (14 lần) |
| 3 | Khi một đường thẳng không đủ | **3D** email khó quấn nhau trên sàn, số sai theo từng vòng |
| 4 | Phải bẻ cong mới chồng được (hàm kích hoạt) | Đường cong sigmoid·ReLU, bốn trường hợp XOR |
| 5 | Đo độ sai và đi xuống (chi phí · hạ gradient) | **3D** quả bóng lăn trên bát chi phí, bước 0.5 / 0.05 |
| 6 | Trục thứ ba và căn chỉnh thang đo (chuẩn hóa) | **3D** thư nâng theo số ký tự, chi phí số gốc và chuẩn hóa, mặt phân định |
| 7 | Học tốt chưa? | Cột tỉ lệ đúng với email chưa từng thấy |
| 8 | Niên biểu | **3D** niên biểu dạng cột |
| 9 | Mã và kết quả | Bảng kết quả, làm sáng dòng mã |
| 10 | Tổng kết và cái giá | **3D** quay về đám mây điểm và mặt phân định |

Kết thúc: giấy màu pixel, 6 thẻ kết quả, Haru·AbaBot·Ruồi giấm lần lượt chào (màn hình AbaBot chuyển xanh).

## Thư mục

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Làm lại

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Nguồn

- Bản gốc: Ahn Sangsun, "Mạng nơ-ron học bằng cách sai", CC BY-NC 4.0
- Niên biểu: Cauchy 1847 (hạ gradient) · Rosenblatt 1958 (perceptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (lan truyền ngược) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Hình: bộ nhân vật [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

Giấy phép: CC BY-NC 4.0 — Ahn Sangsun, "Phòng thí nghiệm 3D của trợ lý Haru TẬP 11 AbaBot học bằng cách sai"

---

<a id="uz"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

# Yordamchi Haruning 3 o‘lchovli laboratoriyasi · EP.11 — Xato qilib o‘rganadigan AbaBot

> 660 ta xatni (havola, belgilar soni, undov) fazoga joylaysiz va spamni ajratishda xato qilib turgan AbaBot **ko‘paytiradi · xatoni o‘lchaydi · o‘lchovlarni tenglashtiradi** — shu jarayonni kuzatasiz.
> Asl muallif: Ahn Sangsun, «Neyron tarmoq xato qilib o‘rganadi» interaktiv sharhi 6-qism ([asl sahifa](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)) — o‘sha soxta xatlar bilan 1–4-qismlar Haru versiyasida qayta hisoblangan.

- Sahifa: `index.html` (GitHub Pages, bitta fayl)
- Ishtirokchilar: Yordamchi Haru · AbaBot (o‘rganayotgan xat tasniflash roboti, maqtalsa ekrani yashil) · Meva pashshasi tadqiqotchisi (shubha) · Doktor (maslahat)
- Savol: **faqat xato qilib turgan AbaBot, xatoli xatlarga qarab spam ajratishni o‘rgana oladimi?**
- 2-qavat tajriba stoli: (22, 0, 10) · maxsus golограмма `perceptron`

## Til

Bu seriyani koreys asl nusxasi va 6 ta tarjimada ko‘rish mumkin.

- Tanlash: sahifaning yuqori menyusidagi 🌐 til tanlovi yoki o‘ng pastdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik o‘tish: koreys sahifasiga birinchi marta kirganda, brauzer tili qo‘llab-quvvatlanadigan bo‘lsa, o‘sha tildagi versiyaga o‘tiladi. Tarjima manzili orqali kirilsa, o‘sha holda ochiladi.
- Manzil oxiriga `?lang=en` kabi qo‘shsangiz, o‘sha tilda to‘g‘ridan-to‘g‘ri ochiladi.
- Tarjima fayllari `nom.tilkodi.html` ko‘rinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Ochish |
|---|---|---|
| 한국어 | `index.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Asosiy raqamlar (ko‘rilmagan xatlar bo‘yicha)

| Asosiy raqamlar | Ekrandagi qiymat | Kodda asl qiymat |
|---|---|---|
| Oson xatlar (ish va reklama spam) · perseptron | **1.000** | 1.0 (14 tuzatish, 3 aylanish, asos 0.714, test 105 ta) |
| Qiyin xatlar (yangiliklar va fishing) · ikki o‘qdan uch o‘q + standartlashtirish | **0.683 → 0.983** | 0.683 → 0.983 (asos 0.667, test 60 ta) |
| Qadam 1 · 200 qadamdan keyin xarajat · asl raqamlar → standartlashtirish | **9.210 → 0.136** | 9.21 → 0.136 |

Boshqa qiymatlar: qiyin xatlar, ikki o‘q perseptron 0.667 (100-aylanishda 72 ta xato) · asl raqamlar qadam 0.000001 xarajat 0.476, test 0.667 · standartlashtirish qadam 0.000001 xarajat 0.693, test 0.967 · xarajat idishi (b = 0) boshlang‘ich 2.209 → qadam 0.5, 60 qadam 0.068 / qadam 0.05 0.489 · XOR bukilishsiz 3/4, ikki ReLU 4/4

## Maʼlumot

`data/mails.csv` — asl muallifning **660 ta soxta xati** (numpy seed 0, haqiqiy xatlar emas). Bo‘lish CSV dagi `split` ustunidan olinadi (xat turining har biridan to‘rtdan biri test uchun).

| Tur | Javob | ta | To‘plam |
|---|---|---|---|
| Ish xatlari | Normal | 300 | Oson |
| Reklama spam | Spam | 120 | Oson |
| Yangiliklar | Normal | 160 | Qiyin |
| Fishing spam | Spam | 80 | Qiyin |

Ekran koordinatasi: x = havolalar soni (0–12), y (yuqori) = belgilar soni ÷ 700, z = undov belgilari soni (0–12).

## Qismlar (0-komiks + 10 ta, 40 ta replika)

| # | Qism | Sahna |
|---|---|---|
| 0 | Komiksda vaziyat | 4 kadrli komiks → xatlar nuqtaga aylanadi, koordinata to‘ri o‘sadi |
| 1 | Kirish: avval xato qilib o‘rganish natijasi | **3D** 660 xatning nuqtalar bulutti, qaror tekisligi, asosiy raqamlar |
| 2 | Ko‘paytir, qo‘sh, xato bo‘lsa tuzat (perseptron) | **3D** Poldagi qaror devori har bir xato xatda buriladi (14 marta) |
| 3 | Bitta chiziq yetmaganda | **3D** Poldagi chigallashgan qiyin xatlar, aylanishdagi xatolar soni |
| 4 | Bukilsa to‘planadi (faollashtirish funksiyasi) | Sigmoid va ReLU egri chiziqlari, XOR to‘rt holati |
| 5 | Qancha xato qilganini o‘lchab pastga tushamiz (xarajat · gradiyent tushish) | **3D** Xarajat idishi ustida dumalaydigan to‘p, qadam 0.5 / 0.05 |
| 6 | Uchinchi o‘q va o‘lchovlarni tenglashtirish (normallashtirish) | **3D** Belgilar balandligida ko‘tarilgan xatlar, asl raqamlar va standartlashtirish xarajatlari, qaror tekisligi |
| 7 | Haqiqatan o‘rgandimmi? | Ko‘rilmagan xatlardagi to‘g‘ri topish ulushi ustunlari |
| 8 | Xronologiya | **3D** Ustunli xronologiya |
| 9 | Kod va natija | Natija jadvali, kod qatorlarini ajratish |
| 10 | Xulosa va narx | **3D** Nuqtalar bulutti va qaror tekisligiga qaytish |

Oxirgi hodisa: piksel qog‘oz parchalari, 6 ta natija kartasi, Haru, AbaBot va Meva pashshasi navbat bilan xayrlashadi (AbaBot ekrani yashil).

## Papka

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Qayta yaratish

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Manba

- Asl muallif: Ahn Sangsun, «Neyron tarmoq xato qilib o‘rganadi», CC BY-NC 4.0
- Xronologiya: Cauchy 1847 (gradiyent tushish) · Rosenblatt 1958 (perseptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (teskari tarqalish) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Rasmlar: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) belgilar to‘plami

Litsenziya: CC BY-NC 4.0 — Ahn Sangsun, «Yordamchi Haruning 3 o‘lchovli laboratoriyasi EP.11 Xato qilib o‘rganadigan AbaBot»

---

<a id="en"></a>

# Assistant Haru's 3D Lab · EP.11 — AbaBot Learns by Getting It Wrong

> Plot 660 emails in a (links, character count, exclamation marks) space, and watch AbaBot, who kept getting spam wrong, learn by **multiplying, measuring its mistakes, and calibrating its scales**.
> Original: Ahn Sangsun, "Neural Nets Learn by Getting It Wrong" interactive commentary Part 6 ([original page](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)). Core Parts 1–4 are recomputed in the Haru version on the same fictional emails.

- Page: `index.html` (GitHub Pages, a single file)
- Cast: Assistant Haru · AbaBot (the mail-sorting robot that learns; its screen turns green when praised) · Fruit Fly Researcher (the skeptic) · Doctor (hints)
- Question: **Can AbaBot, who only got things wrong, learn to sort spam from the mails it got wrong?**
- Second-floor lab bench: (22, 0, 10) · dedicated hologram `perceptron`

## Language

This series is available in the original Korean and six foreign-language editions.

- To choose: use the 🌐 language selector in the top menu, or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Automatic switch: on first visiting the Korean page, if the browser language is supported, you're moved to that language edition. Opening a translated address opens it as is.
- Append `?lang=en` (or similar) to the address to open it in that language right away.
- Language edition files are named `name.languagecode.html`.

<!-- i18n:langtable -->
| Language | File name | View |
|---|---|---|
| 한국어 | `index.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Key numbers (on unseen emails)

| Key number | On-screen value | Original value in reproduction code |
|---|---|---|
| Easy emails (work vs ad spam) · perceptron | **1.000** | 1.0 (14 fixes, 3 rounds, baseline 0.714, test 105 mails) |
| Hard emails (newsletter vs phishing) · two floor axes → three axes + standardization | **0.683 → 0.983** | 0.683 → 0.983 (baseline 0.667, test 60 mails) |
| Step size 1 · cost after 200 steps · raw numbers → standardized | **9.210 → 0.136** | 9.21 → 0.136 |

Other values: hard emails, two-floor-axis perceptron 0.667 (72 mails wrong at round 100) · raw numbers, step size 0.000001, cost 0.476, test 0.667 · standardized, step size 0.000001, cost 0.693, test 0.967 · cost bowl (b = 0) start 2.209 → step size 0.5, 60 steps 0.068 / step size 0.05 0.489 · XOR without bend 3/4, two ReLUs 4/4

## Data

`data/mails.csv` — the **fictional 660 emails** from the original (numpy seed 0, not real emails). For the split, we use the `split` column in the CSV as is (a quarter of each mail type goes to the test set).

| Type | Label | mails | Set |
|---|---|---|---|
| Work email | Normal | 300 | Easy |
| Ad spam | Spam | 120 | Easy |
| Newsletter | Normal | 160 | Hard |
| Phishing spam | Spam | 80 | Hard |

Screen coordinates: x = link count (0–12), y (up) = character count ÷ 700, z = exclamation mark count (0–12).

## Parts (comic 0 + 10, 40 lines)

| # | Part | Scene |
|---|---|---|
| 0 | The situation in comic form | Four comic panels → envelopes become points and the coordinate grid grows |
| 1 | Intro: the results first, learned by getting it wrong | **3D** point cloud of 660 emails, decision plane, key numbers |
| 2 | Multiply, add, and fix mistakes (perceptron) | **3D** the decision wall on the floor plane turns with each wrong mail (14 times) |
| 3 | When one line isn't enough | **3D** hard emails tangled on the floor, wrong count per round |
| 4 | It has to bend to stack up (activation function) | Sigmoid and ReLU curves, the four XOR cases |
| 5 | Measure how wrong you are and go downhill (cost · gradient descent) | **3D** a ball rolling over the cost bowl, step sizes 0.5 / 0.05 |
| 6 | Calibrating the third axis and the scales (regularization) | **3D** emails lifted by character count, raw vs standardized cost, decision plane |
| 7 | Did it really learn? | Bar chart of the share correct on unseen emails |
| 8 | Timeline | **3D** bar timeline |
| 9 | Code and results | Results table, code lines highlighted |
| 10 | Summary and the price | **3D** back to the point cloud and decision plane |

Ending event: pixel confetti, six result cards, and Haru, AbaBot, and the Fruit Fly Researcher greet you in turn (AbaBot's screen is green).

## Folder

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Rebuild

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Sources

- Original: Ahn Sangsun, "Neural Nets Learn by Getting It Wrong," CC BY-NC 4.0
- Timeline: Cauchy 1847 (gradient descent) · Rosenblatt 1958 (perceptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (backpropagation) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Art: character pack [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

License: CC BY-NC 4.0 — Ahn Sangsun, "Haru's 3D Lab EP.11 AbaBot Learns by Getting It Wrong"

---

<a id="zh"></a>

# 助手哈鲁的三维实验室 · EP.11 — 边错边学的算盘宝

> 把 660 封邮件标到（链接、字数、感叹号）空间里，看只会判错的算盘宝如何 **相乘 · 计算误差 · 对齐刻度** 地学习。
> 原作：安尚善，《神经网络边错边学》交互解读第6篇（[原作页面](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)）——用同样的模拟邮件，把核心的第1~4篇按哈鲁版本重新计算。

- 页面：`index.html`（GitHub Pages，单文件）
- 角色：助手哈鲁 · 算盘宝（学习邮件分类的机器人，获得表扬时屏幕变绿）· 果蝇研究员（负责质疑）· 博士（提示）
- 问题：**只会判错的算盘宝，能否只靠判错的邮件学会分拣垃圾邮件？**
- 二层实验台：(22, 0, 10) · 专用全息 `perceptron`

## 语言

本系列有韩文原版和 6 个外语版本可以阅读。

- 选择方法：在页面顶部菜单的 🌐 语言选择框或右下角的 🌐 横幅中选择。所选语言会保存在浏览器中。
- 自动切换：首次进入韩文页面时，如果浏览器语言是支持的语言，会自动切换到对应语言版。通过译本地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，可直接以该语言打开。
- 语言版文件名为 `名称.语言代码.html`。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接查看 |
|---|---|---|
| 한국어 | `index.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 核心数字（以未见过的邮件为准）

| 核心数字 | 页面数值 | 复现代码原始值 |
|---|---|---|
| 简单邮件（业务 vs 广告垃圾）· 感知机 | **1.000** | 1.0（修正 14 次，3 轮，基准线 0.714，测试 105 封） |
| 难邮件（新闻 vs 钓鱼）· 地面两条轴 → 三条轴 + 标准化 | **0.683 → 0.983** | 0.683 → 0.983（基准线 0.667，测试 60 封） |
| 步长 1 · 200 步后的损失 · 原始数字 → 标准化 | **9.210 → 0.136** | 9.21 → 0.136 |

其他数值：难邮件地面两条轴感知机 0.667（第100轮判错 72 封）· 原始数字步长 0.000001 损失 0.476 · 测试 0.667 · 标准化步长 0.000001 损失 0.693 · 测试 0.967 · 损失碗（b = 0）起点 2.209 → 步长 0.5 走 60 步 0.068 / 步长 0.05 0.489 · XOR 无弯折 3/4，两个 ReLU 4/4

## 数据

`data/mails.csv` —— 原作的 **模拟邮件 660 封**（numpy seed 0，并非真实邮件）。划分直接使用 CSV 中的 `split` 列（每类邮件的四分之一作为测试）。

| 类别 | 标签 | 封 | 数据集 |
|---|---|---|---|
| 业务邮件 | 正常 | 300 | 简单 |
| 广告垃圾邮件 | 垃圾 | 120 | 简单 |
| 新闻邮件 | 正常 | 160 | 难 |
| 钓鱼垃圾邮件 | 垃圾 | 80 | 难 |

画面坐标：x = 链接数（0~12），y（上）= 字数 ÷ 700，z = 感叹号数（0~12）。

## 章节（第0张漫画 + 10 个，台词 40 句）

| # | 章节 | 场景 |
|---|---|---|
| 0 | 漫画看情境 | 漫画 4 张 → 信封变成点，坐标网格生长 |
| 1 | 开场：先看边错边学的结果 | **3D** 660 封邮件点云、判定面、核心数字 |
| 2 | 相乘、相加，判错就修正（感知机） | **3D** 地面上的判定墙随判错的邮件转动（第14次） |
| 3 | 一条线不够的时候 | **3D** 地面上缠在一起的难邮件，每轮判错的数量 |
| 4 | 要弯折才能叠加（激活函数） | Sigmoid · ReLU 曲线，XOR 四种情况 |
| 5 | 衡量错得多少，然后向下走（损失 · 梯度下降） | **3D** 在损失碗上滚动的小球，步长 0.5 / 0.05 |
| 6 | 第三条轴和刻度对齐（正则化） | **3D** 按字数抬起的邮件，原始数字与标准化的损失对比，判定面 |
| 7 | 真的学会了吗？ | 用未见过的邮件测得的正确率条形图 |
| 8 | 年表 | **3D** 柱状年表 |
| 9 | 代码与结果 | 结果表，代码行高亮 |
| 10 | 总结与代价 | **3D** 回到点云与判定面 |

结束事件：像素彩纸，6 张结果卡片，哈鲁、算盘宝、果蝇依次打招呼（算盘宝的屏幕变绿）。

## 文件夹

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## 重新生成

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## 出处

- 原作：安尚善，《神经网络边错边学》，CC BY-NC 4.0
- 年表：Cauchy 1847（梯度下降）· Rosenblatt 1958（感知机）· Minsky & Papert 1969（Perceptrons）· Rumelhart, Hinton & Williams 1986（反向传播）· Ioffe & Szegedy 2015（Batch Normalization, arXiv:1502.03167）
- 图像：角色包 [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

许可：CC BY-NC 4.0 —— 安尚善，《助手哈鲁的三维实验室 EP.11 边错边学的算盘宝》

---

<a id="ja"></a>

# 助手ハルの3次元実験室 · EP.11 — 間違えながら学ぶアバボット

> メール660通を（リンク数、文字数、感嘆符）の空間に打ち込み、スパムを仕分けては間違えてばかりいたアバボットが、**掛けて・間違えた分だけ測って・目盛りを合わせながら** 学んでいく過程をご覧ください。
> 原作：アン・サンソン「ニューラルネットワークは間違えながら学ぶ」インタラクティブ解説6話（[原作ページ](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)）— 同じ仮想メールでコアの1〜4話をハル版として計算し直しました。

- ページ：`index.html`（GitHub Pages、ファイル1つ）
- 登場人物：助手ハル · アバボット（間違えながら学ぶメール仕分けロボ、褒められると画面が緑）· ショウジョウバエ研究員（疑い担当）· 博士（ヒント）
- 問い：**間違えてばかりのアバボットは、間違えたメールだけを見てスパムの仕分けを学べるのか？**
- 2階の実験台：(22, 0, 10) · 専用ホログラム `perceptron`

## 言語

このシリーズは韓国語の原本と外国語版6種で見ることができます。

- 選び方：画面最上部のメニューにある🌐言語選択ボックス、または右下の🌐バナーから選びます。選んだ言語はブラウザに記憶されます。
- 自動切り替え：韓国語ページに初めて来たとき、ブラウザの言語が対応言語であればその言語版へ移ります。翻訳版のアドレスで開いた場合はそのまま開きます。
- アドレスの末尾に `?lang=en` のように付けると、その言語で直接開きます。
- 言語版ファイルは `名前.言語コード.html` の形式です。

<!-- i18n:langtable -->
| 言語 | ファイル名 | 直接見る |
|---|---|---|
| 한국어 | `index.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 主要な数字（初めて見るメールでの値）

| 主要な数字 | 画面の値 | 再現コードの元の値 |
|---|---|---|
| 簡単なメール（業務 vs 広告スパム）· パーセプトロン | **1.000** | 1.0（14回修正、3周、基準線 0.714、テスト105通） |
| 難しいメール（ニュースレター vs 詐欺）· 二つの軸 → 三つの軸 + 標準化 | **0.683 → 0.983** | 0.683 → 0.983（基準線 0.667、テスト60通） |
| 歩幅1 · 200歩後の損失 · 元の数字 → 標準化 | **9.210 → 0.136** | 9.21 → 0.136 |

その他の値：難しいメール・床の二つの軸パーセプトロン 0.667（100周目に72通を間違え）· 元の数字 歩幅0.000001 損失 0.476・テスト 0.667 · 標準化 歩幅0.000001 損失 0.693・テスト 0.967 · 損失の器（b = 0）出発 2.209 → 歩幅0.5 60歩 0.068 / 歩幅0.05 0.489 · XOR 折れ目なし 3/4、ReLU二つ 4/4

## データ

`data/mails.csv` — 原作の**仮想メール660通**（numpy seed 0、実際のメールではありません）。分割はCSVの `split` 列（メールの種類ごとに4分の1をテストに）をそのまま使います。

| 種類 | 正解 | 通 | セット |
|---|---|---|---|
| 業務メール | 正常 | 300 | 簡単 |
| 広告スパム | スパム | 120 | 簡単 |
| ニュースレター | 正常 | 160 | 難しい |
| 詐欺スパム | スパム | 80 | 難しい |

画面の座標：x = リンク数（0〜12）、y（上）= 文字数 ÷ 700、z = 感嘆符の数（0〜12）。

## パート（0番のまんが + 10個、せりふ40個）

| # | パート | 場面 |
|---|---|---|
| 0 | まんがで見る状況 | まんが4コマ → 封筒が点になり、座標の格子が育つ |
| 1 | 導入：間違えながら学んだ結果から | **3D** メール660通の点群、判定面、主要な数字 |
| 2 | 掛けて、足して、間違えたら直す（パーセプトロン） | **3D** 床の判定壁が間違えたメールごとに回る（14回） |
| 3 | 線一本ではうまくいかないとき | **3D** 床で絡み合った難しいメール、周回ごとの間違いの数 |
| 4 | 折れてこそ積み重なる（活性化関数） | シグモイド・ReLUの曲線、XORの四つの場合 |
| 5 | どれだけ間違えたかを測って降りていく（損失・勾配降下） | **3D** 損失の器の上を転がるボール、歩幅0.5 / 0.05 |
| 6 | 三つ目の軸と目盛り合わせ（正則化） | **3D** 文字数の高さに持ち上げたメール、元の数字 vs 標準化の損失、判定面 |
| 7 | ちゃんと学べたでしょうか？ | 初めて見るメールでの正解率の棒グラフ |
| 8 | 年表 | **3D** 棒の年表 |
| 9 | コードと結果 | 結果の表、コード行のハイライト |
| 10 | まとめと代償 | **3D** 点群と判定面に戻る |

エンディングイベント：ドット絵の紙吹雪、結果カード6枚、ハル・アバボット・ショウジョウバエが順番にあいさつ（アバボットの画面は緑）。

## フォルダ

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## 作り直す

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## 出典

- 原作：アン・サンソン「ニューラルネットワークは間違えながら学ぶ」、CC BY-NC 4.0
- 年表：Cauchy 1847（勾配降下）· Rosenblatt 1958（パーセプトロン）· Minsky & Papert 1969（Perceptrons）· Rumelhart, Hinton & Williams 1986（誤差逆伝播）· Ioffe & Szegedy 2015（Batch Normalization, arXiv:1502.03167）
- 絵：キャラクターパック [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

ライセンス：CC BY-NC 4.0 — アン・サンソン「助手ハルの3次元実験室 EP.11 間違えながら学ぶアバボット」

---

<a id="uz"></a>

# Yordamchi Haruning 3 o‘lchovli laboratoriyasi · EP.11 — Xato qilib o‘rganadigan AbaBot

> 660 ta xatni (havola, belgilar soni, undov) fazoga joylaysiz va spamni ajratishda xato qilib turgan AbaBot **ko‘paytiradi · xatoni o‘lchaydi · o‘lchovlarni tenglashtiradi** — shu jarayonni kuzatasiz.
> Asl muallif: Ahn Sangsun, «Neyron tarmoq xato qilib o‘rganadi» interaktiv sharhi 6-qism ([asl sahifa](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)) — o‘sha soxta xatlar bilan 1–4-qismlar Haru versiyasida qayta hisoblangan.

- Sahifa: `index.html` (GitHub Pages, bitta fayl)
- Ishtirokchilar: Yordamchi Haru · AbaBot (o‘rganayotgan xat tasniflash roboti, maqtalsa ekrani yashil) · Meva pashshasi tadqiqotchisi (shubha) · Doktor (maslahat)
- Savol: **faqat xato qilib turgan AbaBot, xatoli xatlarga qarab spam ajratishni o‘rgana oladimi?**
- 2-qavat tajriba stoli: (22, 0, 10) · maxsus golограмма `perceptron`

## Til

Bu seriyani koreys asl nusxasi va 6 ta tarjimada ko‘rish mumkin.

- Tanlash: sahifaning yuqori menyusidagi 🌐 til tanlovi yoki o‘ng pastdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik o‘tish: koreys sahifasiga birinchi marta kirganda, brauzer tili qo‘llab-quvvatlanadigan bo‘lsa, o‘sha tildagi versiyaga o‘tiladi. Tarjima manzili orqali kirilsa, o‘sha holda ochiladi.
- Manzil oxiriga `?lang=en` kabi qo‘shsangiz, o‘sha tilda to‘g‘ridan-to‘g‘ri ochiladi.
- Tarjima fayllari `nom.tilkodi.html` ko‘rinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Ochish |
|---|---|---|
| 한국어 | `index.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Asosiy raqamlar (ko‘rilmagan xatlar bo‘yicha)

| Asosiy raqamlar | Ekrandagi qiymat | Kodda asl qiymat |
|---|---|---|
| Oson xatlar (ish va reklama spam) · perseptron | **1.000** | 1.0 (14 tuzatish, 3 aylanish, asos 0.714, test 105 ta) |
| Qiyin xatlar (yangiliklar va fishing) · ikki o‘qdan uch o‘q + standartlashtirish | **0.683 → 0.983** | 0.683 → 0.983 (asos 0.667, test 60 ta) |
| Qadam 1 · 200 qadamdan keyin xarajat · asl raqamlar → standartlashtirish | **9.210 → 0.136** | 9.21 → 0.136 |

Boshqa qiymatlar: qiyin xatlar, ikki o‘q perseptron 0.667 (100-aylanishda 72 ta xato) · asl raqamlar qadam 0.000001 xarajat 0.476, test 0.667 · standartlashtirish qadam 0.000001 xarajat 0.693, test 0.967 · xarajat idishi (b = 0) boshlang‘ich 2.209 → qadam 0.5, 60 qadam 0.068 / qadam 0.05 0.489 · XOR bukilishsiz 3/4, ikki ReLU 4/4

## Maʼlumot

`data/mails.csv` — asl muallifning **660 ta soxta xati** (numpy seed 0, haqiqiy xatlar emas). Bo‘lish CSV dagi `split` ustunidan olinadi (xat turining har biridan to‘rtdan biri test uchun).

| Tur | Javob | ta | To‘plam |
|---|---|---|---|
| Ish xatlari | Normal | 300 | Oson |
| Reklama spam | Spam | 120 | Oson |
| Yangiliklar | Normal | 160 | Qiyin |
| Fishing spam | Spam | 80 | Qiyin |

Ekran koordinatasi: x = havolalar soni (0–12), y (yuqori) = belgilar soni ÷ 700, z = undov belgilari soni (0–12).

## Qismlar (0-komiks + 10 ta, 40 ta replika)

| # | Qism | Sahna |
|---|---|---|
| 0 | Komiksda vaziyat | 4 kadrli komiks → xatlar nuqtaga aylanadi, koordinata to‘ri o‘sadi |
| 1 | Kirish: avval xato qilib o‘rganish natijasi | **3D** 660 xatning nuqtalar bulutti, qaror tekisligi, asosiy raqamlar |
| 2 | Ko‘paytir, qo‘sh, xato bo‘lsa tuzat (perseptron) | **3D** Poldagi qaror devori har bir xato xatda buriladi (14 marta) |
| 3 | Bitta chiziq yetmaganda | **3D** Poldagi chigallashgan qiyin xatlar, aylanishdagi xatolar soni |
| 4 | Bukilsa to‘planadi (faollashtirish funksiyasi) | Sigmoid va ReLU egri chiziqlari, XOR to‘rt holati |
| 5 | Qancha xato qilganini o‘lchab pastga tushamiz (xarajat · gradiyent tushish) | **3D** Xarajat idishi ustida dumalaydigan to‘p, qadam 0.5 / 0.05 |
| 6 | Uchinchi o‘q va o‘lchovlarni tenglashtirish (normallashtirish) | **3D** Belgilar balandligida ko‘tarilgan xatlar, asl raqamlar va standartlashtirish xarajatlari, qaror tekisligi |
| 7 | Haqiqatan o‘rgandimmi? | Ko‘rilmagan xatlardagi to‘g‘ri topish ulushi ustunlari |
| 8 | Xronologiya | **3D** Ustunli xronologiya |
| 9 | Kod va natija | Natija jadvali, kod qatorlarini ajratish |
| 10 | Xulosa va narx | **3D** Nuqtalar bulutti va qaror tekisligiga qaytish |

Oxirgi hodisa: piksel qog‘oz parchalari, 6 ta natija kartasi, Haru, AbaBot va Meva pashshasi navbat bilan xayrlashadi (AbaBot ekrani yashil).

## Papka

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Qayta yaratish

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Manba

- Asl muallif: Ahn Sangsun, «Neyron tarmoq xato qilib o‘rganadi», CC BY-NC 4.0
- Xronologiya: Cauchy 1847 (gradiyent tushish) · Rosenblatt 1958 (perseptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (teskari tarqalish) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Rasmlar: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) belgilar to‘plami

Litsenziya: CC BY-NC 4.0 — Ahn Sangsun, «Yordamchi Haruning 3 o‘lchovli laboratoriyasi EP.11 Xato qilib o‘rganadigan AbaBot»

---

<a id="ru"></a>

# Трёхмерная лаборатория Хару · эпизод 11 — АбаБот учится на своих ошибках

> Наносим 660 писем в пространство (ссылки, число знаков, восклицательные знаки) и смотрим, как АбаБот, который поначалу только ошибался при разделении спама, **перемножает, считает ошибку и выравнивает масштаб**.
> Оригинал: Ан Сангсун, «Нейросеть учится на своих ошибках», интерактивный разбор, часть 6 ([страница оригинала](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)). Части 1–4 пересчитаны на тех же вымышленных письмах в версии Хару.

- Страница: `index.html` (GitHub Pages, один файл)
- Персонажи: ассистентка Хару · АбаБот (ученик-классификатор писем, зелёный экран при похвале) · Исследователь-дрозофила (сомнения) · Доктор (подсказки)
- Вопрос: **сможет ли АбаБот, который только ошибался, научиться разделять спам по ошибочным письмам?**
- Опытный стенд 2 этажа: (22, 0, 10) · отдельная голограмма `perceptron`

## Язык

Этот цикл доступен на корейском оригинале и на шести языках перевода.

- Как выбрать: в верхнем меню выберите язык в поле 🌐 или в баннере 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, страница перейдёт на соответствующую языковую версию. Адрес перевода открывается как есть.
- Чтобы открыть сразу на нужном языке, добавьте к адресу `?lang=en` (или другой код).
- Файлы языковых версий называются `имя.код_языка.html`.

<!-- i18n:langtable -->
| Язык | Файл | Открыть |
|---|---|---|
| 한국어 | `index.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Ключевые числа (на новых письмах)

| Ключевое число | Значение на экране | Исходное значение в коде |
|---|---|---|
| Простые письма (рабочие против рекламного спама) · перцептрон | **1.000** | 1.0 (14 исправлений, 3 круга, базовый 0.714, 105 писем в проверке) |
| Трудные письма (рассылки против фишинга) · две оси → три оси + стандартизация | **0.683 → 0.983** | 0.683 → 0.983 (базовый 0.667, 60 писем в проверке) |
| Шаг 1 · потери через 200 шагов · исходные числа → стандартизация | **9.210 → 0.136** | 9.21 → 0.136 |

Прочие значения: трудные письма, перцептрон на двух осях 0.667 (72 ошибки на 100-м круге) · исходные числа, шаг 0.000001, потери 0.476, проверка 0.667 · стандартизация, шаг 0.000001, потери 0.693, проверка 0.967 · чаша потерь (b = 0) старт 2.209 → шаг 0.5, 60 шагов 0.068 / шаг 0.05 0.489 · XOR без изгиба 3/4, два ReLU 4/4

## данные

`data/mails.csv` — **вымышленные 660 писем** из оригинала (numpy seed 0, не настоящая почта). Разбиение берётся из столбца `split` в CSV (четверть писем каждого типа — в проверку).

| Тип | Ответ | шт. | Набор |
|---|---|---|---|
| Рабочее письмо | обычное | 300 | простые |
| Рекламный спам | спам | 120 | простые |
| Рассылка | обычное | 160 | трудные |
| Фишинговый спам | спам | 80 | трудные |

Координаты экрана: x = число ссылок (0–12), y (вверх) = число знаков ÷ 700, z = число восклицательных знаков (0–12).

## Части (комикс 0 + 10 частей, 40 реплик)

| # | Часть | Сцена |
|---|---|---|
| 0 | Ситуация в комиксе | Комикс из четырёх кадров → конверты становятся точками, сетка координат растёт |
| 1 | Вступление: сначала результат после ошибок | **3D** облако из 660 писем, плоскость решения, ключевые числа |
| 2 | Перемножаем, складываем, ошибаемся — исправляем (перцептрон) | **3D** стена решения на полу поворачивается при каждой ошибке (14 раз) |
| 3 | Когда одной линии мало | **3D** трудные письма на полу перемешаны, ошибки по кругам |
| 4 | Нужно изгибать, чтобы складывать слои (функция активации) | Кривые сигмоиды и ReLU, четыре случая XOR |
| 5 | Измеряем ошибку и спускаемся (функция потерь · градиентный спуск) | **3D** шарик катится по чаше потерь, шаги 0.5 / 0.05 |
| 6 | Третья ось и выравнивание масштаба (регуляризация) | **3D** письма, поднятые по числу знаков, потери с исходными числами и со стандартизацией, плоскость решения |
| 7 | Выучили ли? | Столбики: доля правильных на новых письмах |
| 8 | Хронология | **3D** столбчатая хронология |
| 9 | Код и результаты | Таблица итогов, подсветка строк кода |
| 10 | Итоги и цена | **3D** облако точек и плоскость решения возвращаются |

Финал: пиксельные конфетти, шесть карточек результатов, Хару, АбаБот и дрозофила прощаются по очереди (экран АбаБота зелёный).

## Папка

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Сделать заново

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Источник

- Оригинал: Ан Сангсун, «Нейросеть учится на своих ошибках», CC BY-NC 4.0
- Хронология: Cauchy 1847 (градиентный спуск) · Rosenblatt 1958 (перцептрон) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (обратное распространение) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Рисунки: набор персонажей [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

Лицензия: CC BY-NC 4.0 — Ан Сангсун, «Трёхмерная лаборатория Хару, эпизод 11: АбаБот учится на своих ошибках»

---

<a id="vi"></a>

# Phòng thí nghiệm 3D của trợ lý Haru · TẬP 11 — AbaBot học bằng cách sai

> Chấm 660 email lên không gian (số liên kết, số ký tự, số dấu chấm than), xem AbaBot — vốn chỉ biết sai — học dần bằng **cách nhân, đo độ sai theo mức sai và căn chỉnh thang đo**.
> Bản gốc: Ahn Sangsun, "Mạng nơ-ron học bằng cách sai" giải thích tương tác tập 6 ([trang gốc](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)) — dùng cùng email giả để tính lại phần 1–4 theo phiên bản Haru.

- Trang: `index.html` (GitHub Pages, một tệp)
- Nhân vật: trợ lý Haru · AbaBot (robot phân loại thư đang học, màn hình chuyển xanh khi được khen) · Nhà nghiên cứu Ruồi giấm (phụ trách hoài nghi) · Tiến sĩ (gợi ý)
- Câu hỏi: **AbaBot chỉ biết sai, liệu có học phân loại thư thật không?**
- Bàn thí nghiệm tầng 2: (22, 0, 10) · hologram riêng `perceptron`

## Ngôn ngữ

Loạt bài này có bản gốc tiếng Hàn và 6 bản dịch.

- Cách chọn: chọn trong ô 🌐 ngôn ngữ trên thanh menu cùng cùng, hoặc trên banner 🌐 góc dưới bên phải. Ngôn ngữ đã chọn được trình duyệt ghi nhớ.
- Tự chuyển: khi vào trang tiếng Hàn lần đầu, nếu ngôn ngữ trình duyệt được hỗ trợ thì tự chuyển sang bản ngôn ngữ đó. Vào bằng địa chỉ bản dịch thì mở đúng bản đó.
- Thêm `?lang=en` vào cuối địa chỉ để mở thẳng bằng ngôn ngữ đó.
- Tệp bản ngôn ngữ có dạng `tên.mãngônngữ.html`.

<!-- i18n:langtable -->
| Ngôn ngữ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Các con số chính (theo email chưa từng thấy)

| Con số chính | Giá trị trên màn hình | Giá trị gốc khi tái tạo mã |
|---|---|---|
| Email dễ (công việc và quảng cáo) · perceptron | **1.000** | 1.0 (sửa 14 lần, 3 vòng, đường cơ sở 0.714, kiểm tra 105 thư) |
| Email khó (bản tin và lừa đảo) · hai trục sàn → ba trục + chuẩn hóa | **0.683 → 0.983** | 0.683 → 0.983 (đường cơ sở 0.667, kiểm tra 60 thư) |
| Bước 1 · chi phí sau 200 bước · số gốc → chuẩn hóa | **9.210 → 0.136** | 9.21 → 0.136 |

Giá trị khác: email khó hai trục sàn perceptron 0.667 (vòng 100 còn sai 72 thư) · số gốc bước 0.000001 chi phí 0.476 · kiểm tra 0.667 · chuẩn hóa bước 0.000001 chi phí 0.693 · kiểm tra 0.967 · bát chi phí (b = 0) xuất phát 2.209 → bước 0.5 sau 60 bước 0.068 / bước 0.05 0.489 · XOR không gãy 3/4, hai ReLU 4/4

## Dữ liệu

`data/mails.csv` — **660 email giả** của bản gốc (numpy seed 0, không phải email thật). Chia tập dùng đúng cột `split` trong CSV (1/4 mỗi loại email dùng để kiểm tra).

| Loại | Nhãn | thư | Tập |
|---|---|---|---|
| Thư công việc | Bình thường | 300 | Dễ |
| Quảng cáo | Thư rác | 120 | Dễ |
| Bản tin | Bình thường | 160 | Khó |
| Lừa đảo | Thư rác | 80 | Khó |

Tọa độ màn hình: x = số liên kết (0~12), y (lên trên) = số ký tự ÷ 700, z = số dấu chấm than (0~12).

## Phần (phần 0 truyện tranh + 10 phần, 40 câu thoại)

| # | Phần | Cảnh |
|---|---|---|
| 0 | Tình huống qua truyện tranh | Truyện tranh 4 khung → phong bì thành điểm và lưới tọa độ lớn lên |
| 1 | Mở đầu: kết quả trước đã | **3D** đám mây 660 điểm, mặt phân định, con số chính |
| 2 | Nhân, cộng, sai thì sửa (perceptron) | **3D** bức tường phân định trên sàn xoay mỗi lần thư sai (14 lần) |
| 3 | Khi một đường thẳng không đủ | **3D** email khó quấn nhau trên sàn, số sai theo từng vòng |
| 4 | Phải bẻ cong mới chồng được (hàm kích hoạt) | Đường cong sigmoid·ReLU, bốn trường hợp XOR |
| 5 | Đo độ sai và đi xuống (chi phí · hạ gradient) | **3D** quả bóng lăn trên bát chi phí, bước 0.5 / 0.05 |
| 6 | Trục thứ ba và căn chỉnh thang đo (chuẩn hóa) | **3D** thư nâng theo số ký tự, chi phí số gốc và chuẩn hóa, mặt phân định |
| 7 | Học tốt chưa? | Cột tỉ lệ đúng với email chưa từng thấy |
| 8 | Niên biểu | **3D** niên biểu dạng cột |
| 9 | Mã và kết quả | Bảng kết quả, làm sáng dòng mã |
| 10 | Tổng kết và cái giá | **3D** quay về đám mây điểm và mặt phân định |

Kết thúc: giấy màu pixel, 6 thẻ kết quả, Haru·AbaBot·Ruồi giấm lần lượt chào (màn hình AbaBot chuyển xanh).

## Thư mục

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Làm lại

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Nguồn

- Bản gốc: Ahn Sangsun, "Mạng nơ-ron học bằng cách sai", CC BY-NC 4.0
- Niên biểu: Cauchy 1847 (hạ gradient) · Rosenblatt 1958 (perceptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (lan truyền ngược) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Hình: bộ nhân vật [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

Giấy phép: CC BY-NC 4.0 — Ahn Sangsun, "Phòng thí nghiệm 3D của trợ lý Haru TẬP 11 AbaBot học bằng cách sai"

---

<a id="ru"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

# Трёхмерная лаборатория Хару · эпизод 11 — АбаБот учится на своих ошибках

> Наносим 660 писем в пространство (ссылки, число знаков, восклицательные знаки) и смотрим, как АбаБот, который поначалу только ошибался при разделении спама, **перемножает, считает ошибку и выравнивает масштаб**.
> Оригинал: Ан Сангсун, «Нейросеть учится на своих ошибках», интерактивный разбор, часть 6 ([страница оригинала](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)). Части 1–4 пересчитаны на тех же вымышленных письмах в версии Хару.

- Страница: `index.html` (GitHub Pages, один файл)
- Персонажи: ассистентка Хару · АбаБот (ученик-классификатор писем, зелёный экран при похвале) · Исследователь-дрозофила (сомнения) · Доктор (подсказки)
- Вопрос: **сможет ли АбаБот, который только ошибался, научиться разделять спам по ошибочным письмам?**
- Опытный стенд 2 этажа: (22, 0, 10) · отдельная голограмма `perceptron`

## Язык

Этот цикл доступен на корейском оригинале и на шести языках перевода.

- Как выбрать: в верхнем меню выберите язык в поле 🌐 или в баннере 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, страница перейдёт на соответствующую языковую версию. Адрес перевода открывается как есть.
- Чтобы открыть сразу на нужном языке, добавьте к адресу `?lang=en` (или другой код).
- Файлы языковых версий называются `имя.код_языка.html`.

<!-- i18n:langtable -->
| Язык | Файл | Открыть |
|---|---|---|
| 한국어 | `index.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Ключевые числа (на новых письмах)

| Ключевое число | Значение на экране | Исходное значение в коде |
|---|---|---|
| Простые письма (рабочие против рекламного спама) · перцептрон | **1.000** | 1.0 (14 исправлений, 3 круга, базовый 0.714, 105 писем в проверке) |
| Трудные письма (рассылки против фишинга) · две оси → три оси + стандартизация | **0.683 → 0.983** | 0.683 → 0.983 (базовый 0.667, 60 писем в проверке) |
| Шаг 1 · потери через 200 шагов · исходные числа → стандартизация | **9.210 → 0.136** | 9.21 → 0.136 |

Прочие значения: трудные письма, перцептрон на двух осях 0.667 (72 ошибки на 100-м круге) · исходные числа, шаг 0.000001, потери 0.476, проверка 0.667 · стандартизация, шаг 0.000001, потери 0.693, проверка 0.967 · чаша потерь (b = 0) старт 2.209 → шаг 0.5, 60 шагов 0.068 / шаг 0.05 0.489 · XOR без изгиба 3/4, два ReLU 4/4

## данные

`data/mails.csv` — **вымышленные 660 писем** из оригинала (numpy seed 0, не настоящая почта). Разбиение берётся из столбца `split` в CSV (четверть писем каждого типа — в проверку).

| Тип | Ответ | шт. | Набор |
|---|---|---|---|
| Рабочее письмо | обычное | 300 | простые |
| Рекламный спам | спам | 120 | простые |
| Рассылка | обычное | 160 | трудные |
| Фишинговый спам | спам | 80 | трудные |

Координаты экрана: x = число ссылок (0–12), y (вверх) = число знаков ÷ 700, z = число восклицательных знаков (0–12).

## Части (комикс 0 + 10 частей, 40 реплик)

| # | Часть | Сцена |
|---|---|---|
| 0 | Ситуация в комиксе | Комикс из четырёх кадров → конверты становятся точками, сетка координат растёт |
| 1 | Вступление: сначала результат после ошибок | **3D** облако из 660 писем, плоскость решения, ключевые числа |
| 2 | Перемножаем, складываем, ошибаемся — исправляем (перцептрон) | **3D** стена решения на полу поворачивается при каждой ошибке (14 раз) |
| 3 | Когда одной линии мало | **3D** трудные письма на полу перемешаны, ошибки по кругам |
| 4 | Нужно изгибать, чтобы складывать слои (функция активации) | Кривые сигмоиды и ReLU, четыре случая XOR |
| 5 | Измеряем ошибку и спускаемся (функция потерь · градиентный спуск) | **3D** шарик катится по чаше потерь, шаги 0.5 / 0.05 |
| 6 | Третья ось и выравнивание масштаба (регуляризация) | **3D** письма, поднятые по числу знаков, потери с исходными числами и со стандартизацией, плоскость решения |
| 7 | Выучили ли? | Столбики: доля правильных на новых письмах |
| 8 | Хронология | **3D** столбчатая хронология |
| 9 | Код и результаты | Таблица итогов, подсветка строк кода |
| 10 | Итоги и цена | **3D** облако точек и плоскость решения возвращаются |

Финал: пиксельные конфетти, шесть карточек результатов, Хару, АбаБот и дрозофила прощаются по очереди (экран АбаБота зелёный).

## Папка

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Сделать заново

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Источник

- Оригинал: Ан Сангсун, «Нейросеть учится на своих ошибках», CC BY-NC 4.0
- Хронология: Cauchy 1847 (градиентный спуск) · Rosenblatt 1958 (перцептрон) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (обратное распространение) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Рисунки: набор персонажей [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

Лицензия: CC BY-NC 4.0 — Ан Сангсун, «Трёхмерная лаборатория Хару, эпизод 11: АбаБот учится на своих ошибках»

---

<a id="en"></a>

# Assistant Haru's 3D Lab · EP.11 — AbaBot Learns by Getting It Wrong

> Plot 660 emails in a (links, character count, exclamation marks) space, and watch AbaBot, who kept getting spam wrong, learn by **multiplying, measuring its mistakes, and calibrating its scales**.
> Original: Ahn Sangsun, "Neural Nets Learn by Getting It Wrong" interactive commentary Part 6 ([original page](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)). Core Parts 1–4 are recomputed in the Haru version on the same fictional emails.

- Page: `index.html` (GitHub Pages, a single file)
- Cast: Assistant Haru · AbaBot (the mail-sorting robot that learns; its screen turns green when praised) · Fruit Fly Researcher (the skeptic) · Doctor (hints)
- Question: **Can AbaBot, who only got things wrong, learn to sort spam from the mails it got wrong?**
- Second-floor lab bench: (22, 0, 10) · dedicated hologram `perceptron`

## Language

This series is available in the original Korean and six foreign-language editions.

- To choose: use the 🌐 language selector in the top menu, or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Automatic switch: on first visiting the Korean page, if the browser language is supported, you're moved to that language edition. Opening a translated address opens it as is.
- Append `?lang=en` (or similar) to the address to open it in that language right away.
- Language edition files are named `name.languagecode.html`.

<!-- i18n:langtable -->
| Language | File name | View |
|---|---|---|
| 한국어 | `index.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Key numbers (on unseen emails)

| Key number | On-screen value | Original value in reproduction code |
|---|---|---|
| Easy emails (work vs ad spam) · perceptron | **1.000** | 1.0 (14 fixes, 3 rounds, baseline 0.714, test 105 mails) |
| Hard emails (newsletter vs phishing) · two floor axes → three axes + standardization | **0.683 → 0.983** | 0.683 → 0.983 (baseline 0.667, test 60 mails) |
| Step size 1 · cost after 200 steps · raw numbers → standardized | **9.210 → 0.136** | 9.21 → 0.136 |

Other values: hard emails, two-floor-axis perceptron 0.667 (72 mails wrong at round 100) · raw numbers, step size 0.000001, cost 0.476, test 0.667 · standardized, step size 0.000001, cost 0.693, test 0.967 · cost bowl (b = 0) start 2.209 → step size 0.5, 60 steps 0.068 / step size 0.05 0.489 · XOR without bend 3/4, two ReLUs 4/4

## Data

`data/mails.csv` — the **fictional 660 emails** from the original (numpy seed 0, not real emails). For the split, we use the `split` column in the CSV as is (a quarter of each mail type goes to the test set).

| Type | Label | mails | Set |
|---|---|---|---|
| Work email | Normal | 300 | Easy |
| Ad spam | Spam | 120 | Easy |
| Newsletter | Normal | 160 | Hard |
| Phishing spam | Spam | 80 | Hard |

Screen coordinates: x = link count (0–12), y (up) = character count ÷ 700, z = exclamation mark count (0–12).

## Parts (comic 0 + 10, 40 lines)

| # | Part | Scene |
|---|---|---|
| 0 | The situation in comic form | Four comic panels → envelopes become points and the coordinate grid grows |
| 1 | Intro: the results first, learned by getting it wrong | **3D** point cloud of 660 emails, decision plane, key numbers |
| 2 | Multiply, add, and fix mistakes (perceptron) | **3D** the decision wall on the floor plane turns with each wrong mail (14 times) |
| 3 | When one line isn't enough | **3D** hard emails tangled on the floor, wrong count per round |
| 4 | It has to bend to stack up (activation function) | Sigmoid and ReLU curves, the four XOR cases |
| 5 | Measure how wrong you are and go downhill (cost · gradient descent) | **3D** a ball rolling over the cost bowl, step sizes 0.5 / 0.05 |
| 6 | Calibrating the third axis and the scales (regularization) | **3D** emails lifted by character count, raw vs standardized cost, decision plane |
| 7 | Did it really learn? | Bar chart of the share correct on unseen emails |
| 8 | Timeline | **3D** bar timeline |
| 9 | Code and results | Results table, code lines highlighted |
| 10 | Summary and the price | **3D** back to the point cloud and decision plane |

Ending event: pixel confetti, six result cards, and Haru, AbaBot, and the Fruit Fly Researcher greet you in turn (AbaBot's screen is green).

## Folder

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Rebuild

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Sources

- Original: Ahn Sangsun, "Neural Nets Learn by Getting It Wrong," CC BY-NC 4.0
- Timeline: Cauchy 1847 (gradient descent) · Rosenblatt 1958 (perceptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (backpropagation) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Art: character pack [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

License: CC BY-NC 4.0 — Ahn Sangsun, "Haru's 3D Lab EP.11 AbaBot Learns by Getting It Wrong"

---

<a id="zh"></a>

# 助手哈鲁的三维实验室 · EP.11 — 边错边学的算盘宝

> 把 660 封邮件标到（链接、字数、感叹号）空间里，看只会判错的算盘宝如何 **相乘 · 计算误差 · 对齐刻度** 地学习。
> 原作：安尚善，《神经网络边错边学》交互解读第6篇（[原作页面](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)）——用同样的模拟邮件，把核心的第1~4篇按哈鲁版本重新计算。

- 页面：`index.html`（GitHub Pages，单文件）
- 角色：助手哈鲁 · 算盘宝（学习邮件分类的机器人，获得表扬时屏幕变绿）· 果蝇研究员（负责质疑）· 博士（提示）
- 问题：**只会判错的算盘宝，能否只靠判错的邮件学会分拣垃圾邮件？**
- 二层实验台：(22, 0, 10) · 专用全息 `perceptron`

## 语言

本系列有韩文原版和 6 个外语版本可以阅读。

- 选择方法：在页面顶部菜单的 🌐 语言选择框或右下角的 🌐 横幅中选择。所选语言会保存在浏览器中。
- 自动切换：首次进入韩文页面时，如果浏览器语言是支持的语言，会自动切换到对应语言版。通过译本地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，可直接以该语言打开。
- 语言版文件名为 `名称.语言代码.html`。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接查看 |
|---|---|---|
| 한국어 | `index.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 核心数字（以未见过的邮件为准）

| 核心数字 | 页面数值 | 复现代码原始值 |
|---|---|---|
| 简单邮件（业务 vs 广告垃圾）· 感知机 | **1.000** | 1.0（修正 14 次，3 轮，基准线 0.714，测试 105 封） |
| 难邮件（新闻 vs 钓鱼）· 地面两条轴 → 三条轴 + 标准化 | **0.683 → 0.983** | 0.683 → 0.983（基准线 0.667，测试 60 封） |
| 步长 1 · 200 步后的损失 · 原始数字 → 标准化 | **9.210 → 0.136** | 9.21 → 0.136 |

其他数值：难邮件地面两条轴感知机 0.667（第100轮判错 72 封）· 原始数字步长 0.000001 损失 0.476 · 测试 0.667 · 标准化步长 0.000001 损失 0.693 · 测试 0.967 · 损失碗（b = 0）起点 2.209 → 步长 0.5 走 60 步 0.068 / 步长 0.05 0.489 · XOR 无弯折 3/4，两个 ReLU 4/4

## 数据

`data/mails.csv` —— 原作的 **模拟邮件 660 封**（numpy seed 0，并非真实邮件）。划分直接使用 CSV 中的 `split` 列（每类邮件的四分之一作为测试）。

| 类别 | 标签 | 封 | 数据集 |
|---|---|---|---|
| 业务邮件 | 正常 | 300 | 简单 |
| 广告垃圾邮件 | 垃圾 | 120 | 简单 |
| 新闻邮件 | 正常 | 160 | 难 |
| 钓鱼垃圾邮件 | 垃圾 | 80 | 难 |

画面坐标：x = 链接数（0~12），y（上）= 字数 ÷ 700，z = 感叹号数（0~12）。

## 章节（第0张漫画 + 10 个，台词 40 句）

| # | 章节 | 场景 |
|---|---|---|
| 0 | 漫画看情境 | 漫画 4 张 → 信封变成点，坐标网格生长 |
| 1 | 开场：先看边错边学的结果 | **3D** 660 封邮件点云、判定面、核心数字 |
| 2 | 相乘、相加，判错就修正（感知机） | **3D** 地面上的判定墙随判错的邮件转动（第14次） |
| 3 | 一条线不够的时候 | **3D** 地面上缠在一起的难邮件，每轮判错的数量 |
| 4 | 要弯折才能叠加（激活函数） | Sigmoid · ReLU 曲线，XOR 四种情况 |
| 5 | 衡量错得多少，然后向下走（损失 · 梯度下降） | **3D** 在损失碗上滚动的小球，步长 0.5 / 0.05 |
| 6 | 第三条轴和刻度对齐（正则化） | **3D** 按字数抬起的邮件，原始数字与标准化的损失对比，判定面 |
| 7 | 真的学会了吗？ | 用未见过的邮件测得的正确率条形图 |
| 8 | 年表 | **3D** 柱状年表 |
| 9 | 代码与结果 | 结果表，代码行高亮 |
| 10 | 总结与代价 | **3D** 回到点云与判定面 |

结束事件：像素彩纸，6 张结果卡片，哈鲁、算盘宝、果蝇依次打招呼（算盘宝的屏幕变绿）。

## 文件夹

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## 重新生成

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## 出处

- 原作：安尚善，《神经网络边错边学》，CC BY-NC 4.0
- 年表：Cauchy 1847（梯度下降）· Rosenblatt 1958（感知机）· Minsky & Papert 1969（Perceptrons）· Rumelhart, Hinton & Williams 1986（反向传播）· Ioffe & Szegedy 2015（Batch Normalization, arXiv:1502.03167）
- 图像：角色包 [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

许可：CC BY-NC 4.0 —— 安尚善，《助手哈鲁的三维实验室 EP.11 边错边学的算盘宝》

---

<a id="ja"></a>

# 助手ハルの3次元実験室 · EP.11 — 間違えながら学ぶアバボット

> メール660通を（リンク数、文字数、感嘆符）の空間に打ち込み、スパムを仕分けては間違えてばかりいたアバボットが、**掛けて・間違えた分だけ測って・目盛りを合わせながら** 学んでいく過程をご覧ください。
> 原作：アン・サンソン「ニューラルネットワークは間違えながら学ぶ」インタラクティブ解説6話（[原作ページ](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)）— 同じ仮想メールでコアの1〜4話をハル版として計算し直しました。

- ページ：`index.html`（GitHub Pages、ファイル1つ）
- 登場人物：助手ハル · アバボット（間違えながら学ぶメール仕分けロボ、褒められると画面が緑）· ショウジョウバエ研究員（疑い担当）· 博士（ヒント）
- 問い：**間違えてばかりのアバボットは、間違えたメールだけを見てスパムの仕分けを学べるのか？**
- 2階の実験台：(22, 0, 10) · 専用ホログラム `perceptron`

## 言語

このシリーズは韓国語の原本と外国語版6種で見ることができます。

- 選び方：画面最上部のメニューにある🌐言語選択ボックス、または右下の🌐バナーから選びます。選んだ言語はブラウザに記憶されます。
- 自動切り替え：韓国語ページに初めて来たとき、ブラウザの言語が対応言語であればその言語版へ移ります。翻訳版のアドレスで開いた場合はそのまま開きます。
- アドレスの末尾に `?lang=en` のように付けると、その言語で直接開きます。
- 言語版ファイルは `名前.言語コード.html` の形式です。

<!-- i18n:langtable -->
| 言語 | ファイル名 | 直接見る |
|---|---|---|
| 한국어 | `index.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 主要な数字（初めて見るメールでの値）

| 主要な数字 | 画面の値 | 再現コードの元の値 |
|---|---|---|
| 簡単なメール（業務 vs 広告スパム）· パーセプトロン | **1.000** | 1.0（14回修正、3周、基準線 0.714、テスト105通） |
| 難しいメール（ニュースレター vs 詐欺）· 二つの軸 → 三つの軸 + 標準化 | **0.683 → 0.983** | 0.683 → 0.983（基準線 0.667、テスト60通） |
| 歩幅1 · 200歩後の損失 · 元の数字 → 標準化 | **9.210 → 0.136** | 9.21 → 0.136 |

その他の値：難しいメール・床の二つの軸パーセプトロン 0.667（100周目に72通を間違え）· 元の数字 歩幅0.000001 損失 0.476・テスト 0.667 · 標準化 歩幅0.000001 損失 0.693・テスト 0.967 · 損失の器（b = 0）出発 2.209 → 歩幅0.5 60歩 0.068 / 歩幅0.05 0.489 · XOR 折れ目なし 3/4、ReLU二つ 4/4

## データ

`data/mails.csv` — 原作の**仮想メール660通**（numpy seed 0、実際のメールではありません）。分割はCSVの `split` 列（メールの種類ごとに4分の1をテストに）をそのまま使います。

| 種類 | 正解 | 通 | セット |
|---|---|---|---|
| 業務メール | 正常 | 300 | 簡単 |
| 広告スパム | スパム | 120 | 簡単 |
| ニュースレター | 正常 | 160 | 難しい |
| 詐欺スパム | スパム | 80 | 難しい |

画面の座標：x = リンク数（0〜12）、y（上）= 文字数 ÷ 700、z = 感嘆符の数（0〜12）。

## パート（0番のまんが + 10個、せりふ40個）

| # | パート | 場面 |
|---|---|---|
| 0 | まんがで見る状況 | まんが4コマ → 封筒が点になり、座標の格子が育つ |
| 1 | 導入：間違えながら学んだ結果から | **3D** メール660通の点群、判定面、主要な数字 |
| 2 | 掛けて、足して、間違えたら直す（パーセプトロン） | **3D** 床の判定壁が間違えたメールごとに回る（14回） |
| 3 | 線一本ではうまくいかないとき | **3D** 床で絡み合った難しいメール、周回ごとの間違いの数 |
| 4 | 折れてこそ積み重なる（活性化関数） | シグモイド・ReLUの曲線、XORの四つの場合 |
| 5 | どれだけ間違えたかを測って降りていく（損失・勾配降下） | **3D** 損失の器の上を転がるボール、歩幅0.5 / 0.05 |
| 6 | 三つ目の軸と目盛り合わせ（正則化） | **3D** 文字数の高さに持ち上げたメール、元の数字 vs 標準化の損失、判定面 |
| 7 | ちゃんと学べたでしょうか？ | 初めて見るメールでの正解率の棒グラフ |
| 8 | 年表 | **3D** 棒の年表 |
| 9 | コードと結果 | 結果の表、コード行のハイライト |
| 10 | まとめと代償 | **3D** 点群と判定面に戻る |

エンディングイベント：ドット絵の紙吹雪、結果カード6枚、ハル・アバボット・ショウジョウバエが順番にあいさつ（アバボットの画面は緑）。

## フォルダ

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## 作り直す

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## 出典

- 原作：アン・サンソン「ニューラルネットワークは間違えながら学ぶ」、CC BY-NC 4.0
- 年表：Cauchy 1847（勾配降下）· Rosenblatt 1958（パーセプトロン）· Minsky & Papert 1969（Perceptrons）· Rumelhart, Hinton & Williams 1986（誤差逆伝播）· Ioffe & Szegedy 2015（Batch Normalization, arXiv:1502.03167）
- 絵：キャラクターパック [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

ライセンス：CC BY-NC 4.0 — アン・サンソン「助手ハルの3次元実験室 EP.11 間違えながら学ぶアバボット」

---

<a id="uz"></a>

# Yordamchi Haruning 3 o‘lchovli laboratoriyasi · EP.11 — Xato qilib o‘rganadigan AbaBot

> 660 ta xatni (havola, belgilar soni, undov) fazoga joylaysiz va spamni ajratishda xato qilib turgan AbaBot **ko‘paytiradi · xatoni o‘lchaydi · o‘lchovlarni tenglashtiradi** — shu jarayonni kuzatasiz.
> Asl muallif: Ahn Sangsun, «Neyron tarmoq xato qilib o‘rganadi» interaktiv sharhi 6-qism ([asl sahifa](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)) — o‘sha soxta xatlar bilan 1–4-qismlar Haru versiyasida qayta hisoblangan.

- Sahifa: `index.html` (GitHub Pages, bitta fayl)
- Ishtirokchilar: Yordamchi Haru · AbaBot (o‘rganayotgan xat tasniflash roboti, maqtalsa ekrani yashil) · Meva pashshasi tadqiqotchisi (shubha) · Doktor (maslahat)
- Savol: **faqat xato qilib turgan AbaBot, xatoli xatlarga qarab spam ajratishni o‘rgana oladimi?**
- 2-qavat tajriba stoli: (22, 0, 10) · maxsus golограмма `perceptron`

## Til

Bu seriyani koreys asl nusxasi va 6 ta tarjimada ko‘rish mumkin.

- Tanlash: sahifaning yuqori menyusidagi 🌐 til tanlovi yoki o‘ng pastdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik o‘tish: koreys sahifasiga birinchi marta kirganda, brauzer tili qo‘llab-quvvatlanadigan bo‘lsa, o‘sha tildagi versiyaga o‘tiladi. Tarjima manzili orqali kirilsa, o‘sha holda ochiladi.
- Manzil oxiriga `?lang=en` kabi qo‘shsangiz, o‘sha tilda to‘g‘ridan-to‘g‘ri ochiladi.
- Tarjima fayllari `nom.tilkodi.html` ko‘rinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Ochish |
|---|---|---|
| 한국어 | `index.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Asosiy raqamlar (ko‘rilmagan xatlar bo‘yicha)

| Asosiy raqamlar | Ekrandagi qiymat | Kodda asl qiymat |
|---|---|---|
| Oson xatlar (ish va reklama spam) · perseptron | **1.000** | 1.0 (14 tuzatish, 3 aylanish, asos 0.714, test 105 ta) |
| Qiyin xatlar (yangiliklar va fishing) · ikki o‘qdan uch o‘q + standartlashtirish | **0.683 → 0.983** | 0.683 → 0.983 (asos 0.667, test 60 ta) |
| Qadam 1 · 200 qadamdan keyin xarajat · asl raqamlar → standartlashtirish | **9.210 → 0.136** | 9.21 → 0.136 |

Boshqa qiymatlar: qiyin xatlar, ikki o‘q perseptron 0.667 (100-aylanishda 72 ta xato) · asl raqamlar qadam 0.000001 xarajat 0.476, test 0.667 · standartlashtirish qadam 0.000001 xarajat 0.693, test 0.967 · xarajat idishi (b = 0) boshlang‘ich 2.209 → qadam 0.5, 60 qadam 0.068 / qadam 0.05 0.489 · XOR bukilishsiz 3/4, ikki ReLU 4/4

## Maʼlumot

`data/mails.csv` — asl muallifning **660 ta soxta xati** (numpy seed 0, haqiqiy xatlar emas). Bo‘lish CSV dagi `split` ustunidan olinadi (xat turining har biridan to‘rtdan biri test uchun).

| Tur | Javob | ta | To‘plam |
|---|---|---|---|
| Ish xatlari | Normal | 300 | Oson |
| Reklama spam | Spam | 120 | Oson |
| Yangiliklar | Normal | 160 | Qiyin |
| Fishing spam | Spam | 80 | Qiyin |

Ekran koordinatasi: x = havolalar soni (0–12), y (yuqori) = belgilar soni ÷ 700, z = undov belgilari soni (0–12).

## Qismlar (0-komiks + 10 ta, 40 ta replika)

| # | Qism | Sahna |
|---|---|---|
| 0 | Komiksda vaziyat | 4 kadrli komiks → xatlar nuqtaga aylanadi, koordinata to‘ri o‘sadi |
| 1 | Kirish: avval xato qilib o‘rganish natijasi | **3D** 660 xatning nuqtalar bulutti, qaror tekisligi, asosiy raqamlar |
| 2 | Ko‘paytir, qo‘sh, xato bo‘lsa tuzat (perseptron) | **3D** Poldagi qaror devori har bir xato xatda buriladi (14 marta) |
| 3 | Bitta chiziq yetmaganda | **3D** Poldagi chigallashgan qiyin xatlar, aylanishdagi xatolar soni |
| 4 | Bukilsa to‘planadi (faollashtirish funksiyasi) | Sigmoid va ReLU egri chiziqlari, XOR to‘rt holati |
| 5 | Qancha xato qilganini o‘lchab pastga tushamiz (xarajat · gradiyent tushish) | **3D** Xarajat idishi ustida dumalaydigan to‘p, qadam 0.5 / 0.05 |
| 6 | Uchinchi o‘q va o‘lchovlarni tenglashtirish (normallashtirish) | **3D** Belgilar balandligida ko‘tarilgan xatlar, asl raqamlar va standartlashtirish xarajatlari, qaror tekisligi |
| 7 | Haqiqatan o‘rgandimmi? | Ko‘rilmagan xatlardagi to‘g‘ri topish ulushi ustunlari |
| 8 | Xronologiya | **3D** Ustunli xronologiya |
| 9 | Kod va natija | Natija jadvali, kod qatorlarini ajratish |
| 10 | Xulosa va narx | **3D** Nuqtalar bulutti va qaror tekisligiga qaytish |

Oxirgi hodisa: piksel qog‘oz parchalari, 6 ta natija kartasi, Haru, AbaBot va Meva pashshasi navbat bilan xayrlashadi (AbaBot ekrani yashil).

## Papka

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Qayta yaratish

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Manba

- Asl muallif: Ahn Sangsun, «Neyron tarmoq xato qilib o‘rganadi», CC BY-NC 4.0
- Xronologiya: Cauchy 1847 (gradiyent tushish) · Rosenblatt 1958 (perseptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (teskari tarqalish) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Rasmlar: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) belgilar to‘plami

Litsenziya: CC BY-NC 4.0 — Ahn Sangsun, «Yordamchi Haruning 3 o‘lchovli laboratoriyasi EP.11 Xato qilib o‘rganadigan AbaBot»

---

<a id="ru"></a>

# Трёхмерная лаборатория Хару · эпизод 11 — АбаБот учится на своих ошибках

> Наносим 660 писем в пространство (ссылки, число знаков, восклицательные знаки) и смотрим, как АбаБот, который поначалу только ошибался при разделении спама, **перемножает, считает ошибку и выравнивает масштаб**.
> Оригинал: Ан Сангсун, «Нейросеть учится на своих ошибках», интерактивный разбор, часть 6 ([страница оригинала](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)). Части 1–4 пересчитаны на тех же вымышленных письмах в версии Хару.

- Страница: `index.html` (GitHub Pages, один файл)
- Персонажи: ассистентка Хару · АбаБот (ученик-классификатор писем, зелёный экран при похвале) · Исследователь-дрозофила (сомнения) · Доктор (подсказки)
- Вопрос: **сможет ли АбаБот, который только ошибался, научиться разделять спам по ошибочным письмам?**
- Опытный стенд 2 этажа: (22, 0, 10) · отдельная голограмма `perceptron`

## Язык

Этот цикл доступен на корейском оригинале и на шести языках перевода.

- Как выбрать: в верхнем меню выберите язык в поле 🌐 или в баннере 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, страница перейдёт на соответствующую языковую версию. Адрес перевода открывается как есть.
- Чтобы открыть сразу на нужном языке, добавьте к адресу `?lang=en` (или другой код).
- Файлы языковых версий называются `имя.код_языка.html`.

<!-- i18n:langtable -->
| Язык | Файл | Открыть |
|---|---|---|
| 한국어 | `index.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Ключевые числа (на новых письмах)

| Ключевое число | Значение на экране | Исходное значение в коде |
|---|---|---|
| Простые письма (рабочие против рекламного спама) · перцептрон | **1.000** | 1.0 (14 исправлений, 3 круга, базовый 0.714, 105 писем в проверке) |
| Трудные письма (рассылки против фишинга) · две оси → три оси + стандартизация | **0.683 → 0.983** | 0.683 → 0.983 (базовый 0.667, 60 писем в проверке) |
| Шаг 1 · потери через 200 шагов · исходные числа → стандартизация | **9.210 → 0.136** | 9.21 → 0.136 |

Прочие значения: трудные письма, перцептрон на двух осях 0.667 (72 ошибки на 100-м круге) · исходные числа, шаг 0.000001, потери 0.476, проверка 0.667 · стандартизация, шаг 0.000001, потери 0.693, проверка 0.967 · чаша потерь (b = 0) старт 2.209 → шаг 0.5, 60 шагов 0.068 / шаг 0.05 0.489 · XOR без изгиба 3/4, два ReLU 4/4

## данные

`data/mails.csv` — **вымышленные 660 писем** из оригинала (numpy seed 0, не настоящая почта). Разбиение берётся из столбца `split` в CSV (четверть писем каждого типа — в проверку).

| Тип | Ответ | шт. | Набор |
|---|---|---|---|
| Рабочее письмо | обычное | 300 | простые |
| Рекламный спам | спам | 120 | простые |
| Рассылка | обычное | 160 | трудные |
| Фишинговый спам | спам | 80 | трудные |

Координаты экрана: x = число ссылок (0–12), y (вверх) = число знаков ÷ 700, z = число восклицательных знаков (0–12).

## Части (комикс 0 + 10 частей, 40 реплик)

| # | Часть | Сцена |
|---|---|---|
| 0 | Ситуация в комиксе | Комикс из четырёх кадров → конверты становятся точками, сетка координат растёт |
| 1 | Вступление: сначала результат после ошибок | **3D** облако из 660 писем, плоскость решения, ключевые числа |
| 2 | Перемножаем, складываем, ошибаемся — исправляем (перцептрон) | **3D** стена решения на полу поворачивается при каждой ошибке (14 раз) |
| 3 | Когда одной линии мало | **3D** трудные письма на полу перемешаны, ошибки по кругам |
| 4 | Нужно изгибать, чтобы складывать слои (функция активации) | Кривые сигмоиды и ReLU, четыре случая XOR |
| 5 | Измеряем ошибку и спускаемся (функция потерь · градиентный спуск) | **3D** шарик катится по чаше потерь, шаги 0.5 / 0.05 |
| 6 | Третья ось и выравнивание масштаба (регуляризация) | **3D** письма, поднятые по числу знаков, потери с исходными числами и со стандартизацией, плоскость решения |
| 7 | Выучили ли? | Столбики: доля правильных на новых письмах |
| 8 | Хронология | **3D** столбчатая хронология |
| 9 | Код и результаты | Таблица итогов, подсветка строк кода |
| 10 | Итоги и цена | **3D** облако точек и плоскость решения возвращаются |

Финал: пиксельные конфетти, шесть карточек результатов, Хару, АбаБот и дрозофила прощаются по очереди (экран АбаБота зелёный).

## Папка

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Сделать заново

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Источник

- Оригинал: Ан Сангсун, «Нейросеть учится на своих ошибках», CC BY-NC 4.0
- Хронология: Cauchy 1847 (градиентный спуск) · Rosenblatt 1958 (перцептрон) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (обратное распространение) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Рисунки: набор персонажей [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

Лицензия: CC BY-NC 4.0 — Ан Сангсун, «Трёхмерная лаборатория Хару, эпизод 11: АбаБот учится на своих ошибках»

---

<a id="vi"></a>

# Phòng thí nghiệm 3D của trợ lý Haru · TẬP 11 — AbaBot học bằng cách sai

> Chấm 660 email lên không gian (số liên kết, số ký tự, số dấu chấm than), xem AbaBot — vốn chỉ biết sai — học dần bằng **cách nhân, đo độ sai theo mức sai và căn chỉnh thang đo**.
> Bản gốc: Ahn Sangsun, "Mạng nơ-ron học bằng cách sai" giải thích tương tác tập 6 ([trang gốc](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)) — dùng cùng email giả để tính lại phần 1–4 theo phiên bản Haru.

- Trang: `index.html` (GitHub Pages, một tệp)
- Nhân vật: trợ lý Haru · AbaBot (robot phân loại thư đang học, màn hình chuyển xanh khi được khen) · Nhà nghiên cứu Ruồi giấm (phụ trách hoài nghi) · Tiến sĩ (gợi ý)
- Câu hỏi: **AbaBot chỉ biết sai, liệu có học phân loại thư thật không?**
- Bàn thí nghiệm tầng 2: (22, 0, 10) · hologram riêng `perceptron`

## Ngôn ngữ

Loạt bài này có bản gốc tiếng Hàn và 6 bản dịch.

- Cách chọn: chọn trong ô 🌐 ngôn ngữ trên thanh menu cùng cùng, hoặc trên banner 🌐 góc dưới bên phải. Ngôn ngữ đã chọn được trình duyệt ghi nhớ.
- Tự chuyển: khi vào trang tiếng Hàn lần đầu, nếu ngôn ngữ trình duyệt được hỗ trợ thì tự chuyển sang bản ngôn ngữ đó. Vào bằng địa chỉ bản dịch thì mở đúng bản đó.
- Thêm `?lang=en` vào cuối địa chỉ để mở thẳng bằng ngôn ngữ đó.
- Tệp bản ngôn ngữ có dạng `tên.mãngônngữ.html`.

<!-- i18n:langtable -->
| Ngôn ngữ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Các con số chính (theo email chưa từng thấy)

| Con số chính | Giá trị trên màn hình | Giá trị gốc khi tái tạo mã |
|---|---|---|
| Email dễ (công việc và quảng cáo) · perceptron | **1.000** | 1.0 (sửa 14 lần, 3 vòng, đường cơ sở 0.714, kiểm tra 105 thư) |
| Email khó (bản tin và lừa đảo) · hai trục sàn → ba trục + chuẩn hóa | **0.683 → 0.983** | 0.683 → 0.983 (đường cơ sở 0.667, kiểm tra 60 thư) |
| Bước 1 · chi phí sau 200 bước · số gốc → chuẩn hóa | **9.210 → 0.136** | 9.21 → 0.136 |

Giá trị khác: email khó hai trục sàn perceptron 0.667 (vòng 100 còn sai 72 thư) · số gốc bước 0.000001 chi phí 0.476 · kiểm tra 0.667 · chuẩn hóa bước 0.000001 chi phí 0.693 · kiểm tra 0.967 · bát chi phí (b = 0) xuất phát 2.209 → bước 0.5 sau 60 bước 0.068 / bước 0.05 0.489 · XOR không gãy 3/4, hai ReLU 4/4

## Dữ liệu

`data/mails.csv` — **660 email giả** của bản gốc (numpy seed 0, không phải email thật). Chia tập dùng đúng cột `split` trong CSV (1/4 mỗi loại email dùng để kiểm tra).

| Loại | Nhãn | thư | Tập |
|---|---|---|---|
| Thư công việc | Bình thường | 300 | Dễ |
| Quảng cáo | Thư rác | 120 | Dễ |
| Bản tin | Bình thường | 160 | Khó |
| Lừa đảo | Thư rác | 80 | Khó |

Tọa độ màn hình: x = số liên kết (0~12), y (lên trên) = số ký tự ÷ 700, z = số dấu chấm than (0~12).

## Phần (phần 0 truyện tranh + 10 phần, 40 câu thoại)

| # | Phần | Cảnh |
|---|---|---|
| 0 | Tình huống qua truyện tranh | Truyện tranh 4 khung → phong bì thành điểm và lưới tọa độ lớn lên |
| 1 | Mở đầu: kết quả trước đã | **3D** đám mây 660 điểm, mặt phân định, con số chính |
| 2 | Nhân, cộng, sai thì sửa (perceptron) | **3D** bức tường phân định trên sàn xoay mỗi lần thư sai (14 lần) |
| 3 | Khi một đường thẳng không đủ | **3D** email khó quấn nhau trên sàn, số sai theo từng vòng |
| 4 | Phải bẻ cong mới chồng được (hàm kích hoạt) | Đường cong sigmoid·ReLU, bốn trường hợp XOR |
| 5 | Đo độ sai và đi xuống (chi phí · hạ gradient) | **3D** quả bóng lăn trên bát chi phí, bước 0.5 / 0.05 |
| 6 | Trục thứ ba và căn chỉnh thang đo (chuẩn hóa) | **3D** thư nâng theo số ký tự, chi phí số gốc và chuẩn hóa, mặt phân định |
| 7 | Học tốt chưa? | Cột tỉ lệ đúng với email chưa từng thấy |
| 8 | Niên biểu | **3D** niên biểu dạng cột |
| 9 | Mã và kết quả | Bảng kết quả, làm sáng dòng mã |
| 10 | Tổng kết và cái giá | **3D** quay về đám mây điểm và mặt phân định |

Kết thúc: giấy màu pixel, 6 thẻ kết quả, Haru·AbaBot·Ruồi giấm lần lượt chào (màn hình AbaBot chuyển xanh).

## Thư mục

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Làm lại

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Nguồn

- Bản gốc: Ahn Sangsun, "Mạng nơ-ron học bằng cách sai", CC BY-NC 4.0
- Niên biểu: Cauchy 1847 (hạ gradient) · Rosenblatt 1958 (perceptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (lan truyền ngược) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Hình: bộ nhân vật [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

Giấy phép: CC BY-NC 4.0 — Ahn Sangsun, "Phòng thí nghiệm 3D của trợ lý Haru TẬP 11 AbaBot học bằng cách sai"

---

<a id="vi"></a>

**[한국어](#ko) · [English](#en) · [中文](#zh) · [日本語](#ja) · [Oʻzbekcha](#uz) · [Русский](#ru) · [Tiếng Việt](#vi)**

---

<a id="ko"></a>

# Phòng thí nghiệm 3D của trợ lý Haru · TẬP 11 — AbaBot học bằng cách sai

> Chấm 660 email lên không gian (số liên kết, số ký tự, số dấu chấm than), xem AbaBot — vốn chỉ biết sai — học dần bằng **cách nhân, đo độ sai theo mức sai và căn chỉnh thang đo**.
> Bản gốc: Ahn Sangsun, "Mạng nơ-ron học bằng cách sai" giải thích tương tác tập 6 ([trang gốc](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)) — dùng cùng email giả để tính lại phần 1–4 theo phiên bản Haru.

- Trang: `index.html` (GitHub Pages, một tệp)
- Nhân vật: trợ lý Haru · AbaBot (robot phân loại thư đang học, màn hình chuyển xanh khi được khen) · Nhà nghiên cứu Ruồi giấm (phụ trách hoài nghi) · Tiến sĩ (gợi ý)
- Câu hỏi: **AbaBot chỉ biết sai, liệu có học phân loại thư thật không?**
- Bàn thí nghiệm tầng 2: (22, 0, 10) · hologram riêng `perceptron`

## Ngôn ngữ

Loạt bài này có bản gốc tiếng Hàn và 6 bản dịch.

- Cách chọn: chọn trong ô 🌐 ngôn ngữ trên thanh menu cùng cùng, hoặc trên banner 🌐 góc dưới bên phải. Ngôn ngữ đã chọn được trình duyệt ghi nhớ.
- Tự chuyển: khi vào trang tiếng Hàn lần đầu, nếu ngôn ngữ trình duyệt được hỗ trợ thì tự chuyển sang bản ngôn ngữ đó. Vào bằng địa chỉ bản dịch thì mở đúng bản đó.
- Thêm `?lang=en` vào cuối địa chỉ để mở thẳng bằng ngôn ngữ đó.
- Tệp bản ngôn ngữ có dạng `tên.mãngônngữ.html`.

<!-- i18n:langtable -->
| Ngôn ngữ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Các con số chính (theo email chưa từng thấy)

| Con số chính | Giá trị trên màn hình | Giá trị gốc khi tái tạo mã |
|---|---|---|
| Email dễ (công việc và quảng cáo) · perceptron | **1.000** | 1.0 (sửa 14 lần, 3 vòng, đường cơ sở 0.714, kiểm tra 105 thư) |
| Email khó (bản tin và lừa đảo) · hai trục sàn → ba trục + chuẩn hóa | **0.683 → 0.983** | 0.683 → 0.983 (đường cơ sở 0.667, kiểm tra 60 thư) |
| Bước 1 · chi phí sau 200 bước · số gốc → chuẩn hóa | **9.210 → 0.136** | 9.21 → 0.136 |

Giá trị khác: email khó hai trục sàn perceptron 0.667 (vòng 100 còn sai 72 thư) · số gốc bước 0.000001 chi phí 0.476 · kiểm tra 0.667 · chuẩn hóa bước 0.000001 chi phí 0.693 · kiểm tra 0.967 · bát chi phí (b = 0) xuất phát 2.209 → bước 0.5 sau 60 bước 0.068 / bước 0.05 0.489 · XOR không gãy 3/4, hai ReLU 4/4

## Dữ liệu

`data/mails.csv` — **660 email giả** của bản gốc (numpy seed 0, không phải email thật). Chia tập dùng đúng cột `split` trong CSV (1/4 mỗi loại email dùng để kiểm tra).

| Loại | Nhãn | thư | Tập |
|---|---|---|---|
| Thư công việc | Bình thường | 300 | Dễ |
| Quảng cáo | Thư rác | 120 | Dễ |
| Bản tin | Bình thường | 160 | Khó |
| Lừa đảo | Thư rác | 80 | Khó |

Tọa độ màn hình: x = số liên kết (0~12), y (lên trên) = số ký tự ÷ 700, z = số dấu chấm than (0~12).

## Phần (phần 0 truyện tranh + 10 phần, 40 câu thoại)

| # | Phần | Cảnh |
|---|---|---|
| 0 | Tình huống qua truyện tranh | Truyện tranh 4 khung → phong bì thành điểm và lưới tọa độ lớn lên |
| 1 | Mở đầu: kết quả trước đã | **3D** đám mây 660 điểm, mặt phân định, con số chính |
| 2 | Nhân, cộng, sai thì sửa (perceptron) | **3D** bức tường phân định trên sàn xoay mỗi lần thư sai (14 lần) |
| 3 | Khi một đường thẳng không đủ | **3D** email khó quấn nhau trên sàn, số sai theo từng vòng |
| 4 | Phải bẻ cong mới chồng được (hàm kích hoạt) | Đường cong sigmoid·ReLU, bốn trường hợp XOR |
| 5 | Đo độ sai và đi xuống (chi phí · hạ gradient) | **3D** quả bóng lăn trên bát chi phí, bước 0.5 / 0.05 |
| 6 | Trục thứ ba và căn chỉnh thang đo (chuẩn hóa) | **3D** thư nâng theo số ký tự, chi phí số gốc và chuẩn hóa, mặt phân định |
| 7 | Học tốt chưa? | Cột tỉ lệ đúng với email chưa từng thấy |
| 8 | Niên biểu | **3D** niên biểu dạng cột |
| 9 | Mã và kết quả | Bảng kết quả, làm sáng dòng mã |
| 10 | Tổng kết và cái giá | **3D** quay về đám mây điểm và mặt phân định |

Kết thúc: giấy màu pixel, 6 thẻ kết quả, Haru·AbaBot·Ruồi giấm lần lượt chào (màn hình AbaBot chuyển xanh).

## Thư mục

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Làm lại

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Nguồn

- Bản gốc: Ahn Sangsun, "Mạng nơ-ron học bằng cách sai", CC BY-NC 4.0
- Niên biểu: Cauchy 1847 (hạ gradient) · Rosenblatt 1958 (perceptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (lan truyền ngược) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Hình: bộ nhân vật [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

Giấy phép: CC BY-NC 4.0 — Ahn Sangsun, "Phòng thí nghiệm 3D của trợ lý Haru TẬP 11 AbaBot học bằng cách sai"

---

<a id="en"></a>

# Assistant Haru's 3D Lab · EP.11 — AbaBot Learns by Getting It Wrong

> Plot 660 emails in a (links, character count, exclamation marks) space, and watch AbaBot, who kept getting spam wrong, learn by **multiplying, measuring its mistakes, and calibrating its scales**.
> Original: Ahn Sangsun, "Neural Nets Learn by Getting It Wrong" interactive commentary Part 6 ([original page](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)). Core Parts 1–4 are recomputed in the Haru version on the same fictional emails.

- Page: `index.html` (GitHub Pages, a single file)
- Cast: Assistant Haru · AbaBot (the mail-sorting robot that learns; its screen turns green when praised) · Fruit Fly Researcher (the skeptic) · Doctor (hints)
- Question: **Can AbaBot, who only got things wrong, learn to sort spam from the mails it got wrong?**
- Second-floor lab bench: (22, 0, 10) · dedicated hologram `perceptron`

## Language

This series is available in the original Korean and six foreign-language editions.

- To choose: use the 🌐 language selector in the top menu, or the 🌐 banner at the bottom right. Your choice is remembered in the browser.
- Automatic switch: on first visiting the Korean page, if the browser language is supported, you're moved to that language edition. Opening a translated address opens it as is.
- Append `?lang=en` (or similar) to the address to open it in that language right away.
- Language edition files are named `name.languagecode.html`.

<!-- i18n:langtable -->
| Language | File name | View |
|---|---|---|
| 한국어 | `index.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [View](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Key numbers (on unseen emails)

| Key number | On-screen value | Original value in reproduction code |
|---|---|---|
| Easy emails (work vs ad spam) · perceptron | **1.000** | 1.0 (14 fixes, 3 rounds, baseline 0.714, test 105 mails) |
| Hard emails (newsletter vs phishing) · two floor axes → three axes + standardization | **0.683 → 0.983** | 0.683 → 0.983 (baseline 0.667, test 60 mails) |
| Step size 1 · cost after 200 steps · raw numbers → standardized | **9.210 → 0.136** | 9.21 → 0.136 |

Other values: hard emails, two-floor-axis perceptron 0.667 (72 mails wrong at round 100) · raw numbers, step size 0.000001, cost 0.476, test 0.667 · standardized, step size 0.000001, cost 0.693, test 0.967 · cost bowl (b = 0) start 2.209 → step size 0.5, 60 steps 0.068 / step size 0.05 0.489 · XOR without bend 3/4, two ReLUs 4/4

## Data

`data/mails.csv` — the **fictional 660 emails** from the original (numpy seed 0, not real emails). For the split, we use the `split` column in the CSV as is (a quarter of each mail type goes to the test set).

| Type | Label | mails | Set |
|---|---|---|---|
| Work email | Normal | 300 | Easy |
| Ad spam | Spam | 120 | Easy |
| Newsletter | Normal | 160 | Hard |
| Phishing spam | Spam | 80 | Hard |

Screen coordinates: x = link count (0–12), y (up) = character count ÷ 700, z = exclamation mark count (0–12).

## Parts (comic 0 + 10, 40 lines)

| # | Part | Scene |
|---|---|---|
| 0 | The situation in comic form | Four comic panels → envelopes become points and the coordinate grid grows |
| 1 | Intro: the results first, learned by getting it wrong | **3D** point cloud of 660 emails, decision plane, key numbers |
| 2 | Multiply, add, and fix mistakes (perceptron) | **3D** the decision wall on the floor plane turns with each wrong mail (14 times) |
| 3 | When one line isn't enough | **3D** hard emails tangled on the floor, wrong count per round |
| 4 | It has to bend to stack up (activation function) | Sigmoid and ReLU curves, the four XOR cases |
| 5 | Measure how wrong you are and go downhill (cost · gradient descent) | **3D** a ball rolling over the cost bowl, step sizes 0.5 / 0.05 |
| 6 | Calibrating the third axis and the scales (regularization) | **3D** emails lifted by character count, raw vs standardized cost, decision plane |
| 7 | Did it really learn? | Bar chart of the share correct on unseen emails |
| 8 | Timeline | **3D** bar timeline |
| 9 | Code and results | Results table, code lines highlighted |
| 10 | Summary and the price | **3D** back to the point cloud and decision plane |

Ending event: pixel confetti, six result cards, and Haru, AbaBot, and the Fruit Fly Researcher greet you in turn (AbaBot's screen is green).

## Folder

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Rebuild

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Sources

- Original: Ahn Sangsun, "Neural Nets Learn by Getting It Wrong," CC BY-NC 4.0
- Timeline: Cauchy 1847 (gradient descent) · Rosenblatt 1958 (perceptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (backpropagation) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Art: character pack [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

License: CC BY-NC 4.0 — Ahn Sangsun, "Haru's 3D Lab EP.11 AbaBot Learns by Getting It Wrong"

---

<a id="zh"></a>

# 助手哈鲁的三维实验室 · EP.11 — 边错边学的算盘宝

> 把 660 封邮件标到（链接、字数、感叹号）空间里，看只会判错的算盘宝如何 **相乘 · 计算误差 · 对齐刻度** 地学习。
> 原作：安尚善，《神经网络边错边学》交互解读第6篇（[原作页面](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)）——用同样的模拟邮件，把核心的第1~4篇按哈鲁版本重新计算。

- 页面：`index.html`（GitHub Pages，单文件）
- 角色：助手哈鲁 · 算盘宝（学习邮件分类的机器人，获得表扬时屏幕变绿）· 果蝇研究员（负责质疑）· 博士（提示）
- 问题：**只会判错的算盘宝，能否只靠判错的邮件学会分拣垃圾邮件？**
- 二层实验台：(22, 0, 10) · 专用全息 `perceptron`

## 语言

本系列有韩文原版和 6 个外语版本可以阅读。

- 选择方法：在页面顶部菜单的 🌐 语言选择框或右下角的 🌐 横幅中选择。所选语言会保存在浏览器中。
- 自动切换：首次进入韩文页面时，如果浏览器语言是支持的语言，会自动切换到对应语言版。通过译本地址进入时则直接打开。
- 在地址末尾加上 `?lang=en` 这样的参数，可直接以该语言打开。
- 语言版文件名为 `名称.语言代码.html`。

<!-- i18n:langtable -->
| 语言 | 文件名 | 直接查看 |
|---|---|---|
| 한국어 | `index.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接查看](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 核心数字（以未见过的邮件为准）

| 核心数字 | 页面数值 | 复现代码原始值 |
|---|---|---|
| 简单邮件（业务 vs 广告垃圾）· 感知机 | **1.000** | 1.0（修正 14 次，3 轮，基准线 0.714，测试 105 封） |
| 难邮件（新闻 vs 钓鱼）· 地面两条轴 → 三条轴 + 标准化 | **0.683 → 0.983** | 0.683 → 0.983（基准线 0.667，测试 60 封） |
| 步长 1 · 200 步后的损失 · 原始数字 → 标准化 | **9.210 → 0.136** | 9.21 → 0.136 |

其他数值：难邮件地面两条轴感知机 0.667（第100轮判错 72 封）· 原始数字步长 0.000001 损失 0.476 · 测试 0.667 · 标准化步长 0.000001 损失 0.693 · 测试 0.967 · 损失碗（b = 0）起点 2.209 → 步长 0.5 走 60 步 0.068 / 步长 0.05 0.489 · XOR 无弯折 3/4，两个 ReLU 4/4

## 数据

`data/mails.csv` —— 原作的 **模拟邮件 660 封**（numpy seed 0，并非真实邮件）。划分直接使用 CSV 中的 `split` 列（每类邮件的四分之一作为测试）。

| 类别 | 标签 | 封 | 数据集 |
|---|---|---|---|
| 业务邮件 | 正常 | 300 | 简单 |
| 广告垃圾邮件 | 垃圾 | 120 | 简单 |
| 新闻邮件 | 正常 | 160 | 难 |
| 钓鱼垃圾邮件 | 垃圾 | 80 | 难 |

画面坐标：x = 链接数（0~12），y（上）= 字数 ÷ 700，z = 感叹号数（0~12）。

## 章节（第0张漫画 + 10 个，台词 40 句）

| # | 章节 | 场景 |
|---|---|---|
| 0 | 漫画看情境 | 漫画 4 张 → 信封变成点，坐标网格生长 |
| 1 | 开场：先看边错边学的结果 | **3D** 660 封邮件点云、判定面、核心数字 |
| 2 | 相乘、相加，判错就修正（感知机） | **3D** 地面上的判定墙随判错的邮件转动（第14次） |
| 3 | 一条线不够的时候 | **3D** 地面上缠在一起的难邮件，每轮判错的数量 |
| 4 | 要弯折才能叠加（激活函数） | Sigmoid · ReLU 曲线，XOR 四种情况 |
| 5 | 衡量错得多少，然后向下走（损失 · 梯度下降） | **3D** 在损失碗上滚动的小球，步长 0.5 / 0.05 |
| 6 | 第三条轴和刻度对齐（正则化） | **3D** 按字数抬起的邮件，原始数字与标准化的损失对比，判定面 |
| 7 | 真的学会了吗？ | 用未见过的邮件测得的正确率条形图 |
| 8 | 年表 | **3D** 柱状年表 |
| 9 | 代码与结果 | 结果表，代码行高亮 |
| 10 | 总结与代价 | **3D** 回到点云与判定面 |

结束事件：像素彩纸，6 张结果卡片，哈鲁、算盘宝、果蝇依次打招呼（算盘宝的屏幕变绿）。

## 文件夹

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## 重新生成

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## 出处

- 原作：安尚善，《神经网络边错边学》，CC BY-NC 4.0
- 年表：Cauchy 1847（梯度下降）· Rosenblatt 1958（感知机）· Minsky & Papert 1969（Perceptrons）· Rumelhart, Hinton & Williams 1986（反向传播）· Ioffe & Szegedy 2015（Batch Normalization, arXiv:1502.03167）
- 图像：角色包 [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

许可：CC BY-NC 4.0 —— 安尚善，《助手哈鲁的三维实验室 EP.11 边错边学的算盘宝》

---

<a id="ja"></a>

# 助手ハルの3次元実験室 · EP.11 — 間違えながら学ぶアバボット

> メール660通を（リンク数、文字数、感嘆符）の空間に打ち込み、スパムを仕分けては間違えてばかりいたアバボットが、**掛けて・間違えた分だけ測って・目盛りを合わせながら** 学んでいく過程をご覧ください。
> 原作：アン・サンソン「ニューラルネットワークは間違えながら学ぶ」インタラクティブ解説6話（[原作ページ](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)）— 同じ仮想メールでコアの1〜4話をハル版として計算し直しました。

- ページ：`index.html`（GitHub Pages、ファイル1つ）
- 登場人物：助手ハル · アバボット（間違えながら学ぶメール仕分けロボ、褒められると画面が緑）· ショウジョウバエ研究員（疑い担当）· 博士（ヒント）
- 問い：**間違えてばかりのアバボットは、間違えたメールだけを見てスパムの仕分けを学べるのか？**
- 2階の実験台：(22, 0, 10) · 専用ホログラム `perceptron`

## 言語

このシリーズは韓国語の原本と外国語版6種で見ることができます。

- 選び方：画面最上部のメニューにある🌐言語選択ボックス、または右下の🌐バナーから選びます。選んだ言語はブラウザに記憶されます。
- 自動切り替え：韓国語ページに初めて来たとき、ブラウザの言語が対応言語であればその言語版へ移ります。翻訳版のアドレスで開いた場合はそのまま開きます。
- アドレスの末尾に `?lang=en` のように付けると、その言語で直接開きます。
- 言語版ファイルは `名前.言語コード.html` の形式です。

<!-- i18n:langtable -->
| 言語 | ファイル名 | 直接見る |
|---|---|---|
| 한국어 | `index.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [直接見る](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## 主要な数字（初めて見るメールでの値）

| 主要な数字 | 画面の値 | 再現コードの元の値 |
|---|---|---|
| 簡単なメール（業務 vs 広告スパム）· パーセプトロン | **1.000** | 1.0（14回修正、3周、基準線 0.714、テスト105通） |
| 難しいメール（ニュースレター vs 詐欺）· 二つの軸 → 三つの軸 + 標準化 | **0.683 → 0.983** | 0.683 → 0.983（基準線 0.667、テスト60通） |
| 歩幅1 · 200歩後の損失 · 元の数字 → 標準化 | **9.210 → 0.136** | 9.21 → 0.136 |

その他の値：難しいメール・床の二つの軸パーセプトロン 0.667（100周目に72通を間違え）· 元の数字 歩幅0.000001 損失 0.476・テスト 0.667 · 標準化 歩幅0.000001 損失 0.693・テスト 0.967 · 損失の器（b = 0）出発 2.209 → 歩幅0.5 60歩 0.068 / 歩幅0.05 0.489 · XOR 折れ目なし 3/4、ReLU二つ 4/4

## データ

`data/mails.csv` — 原作の**仮想メール660通**（numpy seed 0、実際のメールではありません）。分割はCSVの `split` 列（メールの種類ごとに4分の1をテストに）をそのまま使います。

| 種類 | 正解 | 通 | セット |
|---|---|---|---|
| 業務メール | 正常 | 300 | 簡単 |
| 広告スパム | スパム | 120 | 簡単 |
| ニュースレター | 正常 | 160 | 難しい |
| 詐欺スパム | スパム | 80 | 難しい |

画面の座標：x = リンク数（0〜12）、y（上）= 文字数 ÷ 700、z = 感嘆符の数（0〜12）。

## パート（0番のまんが + 10個、せりふ40個）

| # | パート | 場面 |
|---|---|---|
| 0 | まんがで見る状況 | まんが4コマ → 封筒が点になり、座標の格子が育つ |
| 1 | 導入：間違えながら学んだ結果から | **3D** メール660通の点群、判定面、主要な数字 |
| 2 | 掛けて、足して、間違えたら直す（パーセプトロン） | **3D** 床の判定壁が間違えたメールごとに回る（14回） |
| 3 | 線一本ではうまくいかないとき | **3D** 床で絡み合った難しいメール、周回ごとの間違いの数 |
| 4 | 折れてこそ積み重なる（活性化関数） | シグモイド・ReLUの曲線、XORの四つの場合 |
| 5 | どれだけ間違えたかを測って降りていく（損失・勾配降下） | **3D** 損失の器の上を転がるボール、歩幅0.5 / 0.05 |
| 6 | 三つ目の軸と目盛り合わせ（正則化） | **3D** 文字数の高さに持ち上げたメール、元の数字 vs 標準化の損失、判定面 |
| 7 | ちゃんと学べたでしょうか？ | 初めて見るメールでの正解率の棒グラフ |
| 8 | 年表 | **3D** 棒の年表 |
| 9 | コードと結果 | 結果の表、コード行のハイライト |
| 10 | まとめと代償 | **3D** 点群と判定面に戻る |

エンディングイベント：ドット絵の紙吹雪、結果カード6枚、ハル・アバボット・ショウジョウバエが順番にあいさつ（アバボットの画面は緑）。

## フォルダ

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## 作り直す

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## 出典

- 原作：アン・サンソン「ニューラルネットワークは間違えながら学ぶ」、CC BY-NC 4.0
- 年表：Cauchy 1847（勾配降下）· Rosenblatt 1958（パーセプトロン）· Minsky & Papert 1969（Perceptrons）· Rumelhart, Hinton & Williams 1986（誤差逆伝播）· Ioffe & Szegedy 2015（Batch Normalization, arXiv:1502.03167）
- 絵：キャラクターパック [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

ライセンス：CC BY-NC 4.0 — アン・サンソン「助手ハルの3次元実験室 EP.11 間違えながら学ぶアバボット」

---

<a id="uz"></a>

# Yordamchi Haruning 3 o‘lchovli laboratoriyasi · EP.11 — Xato qilib o‘rganadigan AbaBot

> 660 ta xatni (havola, belgilar soni, undov) fazoga joylaysiz va spamni ajratishda xato qilib turgan AbaBot **ko‘paytiradi · xatoni o‘lchaydi · o‘lchovlarni tenglashtiradi** — shu jarayonni kuzatasiz.
> Asl muallif: Ahn Sangsun, «Neyron tarmoq xato qilib o‘rganadi» interaktiv sharhi 6-qism ([asl sahifa](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)) — o‘sha soxta xatlar bilan 1–4-qismlar Haru versiyasida qayta hisoblangan.

- Sahifa: `index.html` (GitHub Pages, bitta fayl)
- Ishtirokchilar: Yordamchi Haru · AbaBot (o‘rganayotgan xat tasniflash roboti, maqtalsa ekrani yashil) · Meva pashshasi tadqiqotchisi (shubha) · Doktor (maslahat)
- Savol: **faqat xato qilib turgan AbaBot, xatoli xatlarga qarab spam ajratishni o‘rgana oladimi?**
- 2-qavat tajriba stoli: (22, 0, 10) · maxsus golограмма `perceptron`

## Til

Bu seriyani koreys asl nusxasi va 6 ta tarjimada ko‘rish mumkin.

- Tanlash: sahifaning yuqori menyusidagi 🌐 til tanlovi yoki o‘ng pastdagi 🌐 bannerdan tanlang. Tanlangan til brauzerda eslab qolinadi.
- Avtomatik o‘tish: koreys sahifasiga birinchi marta kirganda, brauzer tili qo‘llab-quvvatlanadigan bo‘lsa, o‘sha tildagi versiyaga o‘tiladi. Tarjima manzili orqali kirilsa, o‘sha holda ochiladi.
- Manzil oxiriga `?lang=en` kabi qo‘shsangiz, o‘sha tilda to‘g‘ridan-to‘g‘ri ochiladi.
- Tarjima fayllari `nom.tilkodi.html` ko‘rinishida.

<!-- i18n:langtable -->
| Til | Fayl nomi | Ochish |
|---|---|---|
| 한국어 | `index.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Ochish](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Asosiy raqamlar (ko‘rilmagan xatlar bo‘yicha)

| Asosiy raqamlar | Ekrandagi qiymat | Kodda asl qiymat |
|---|---|---|
| Oson xatlar (ish va reklama spam) · perseptron | **1.000** | 1.0 (14 tuzatish, 3 aylanish, asos 0.714, test 105 ta) |
| Qiyin xatlar (yangiliklar va fishing) · ikki o‘qdan uch o‘q + standartlashtirish | **0.683 → 0.983** | 0.683 → 0.983 (asos 0.667, test 60 ta) |
| Qadam 1 · 200 qadamdan keyin xarajat · asl raqamlar → standartlashtirish | **9.210 → 0.136** | 9.21 → 0.136 |

Boshqa qiymatlar: qiyin xatlar, ikki o‘q perseptron 0.667 (100-aylanishda 72 ta xato) · asl raqamlar qadam 0.000001 xarajat 0.476, test 0.667 · standartlashtirish qadam 0.000001 xarajat 0.693, test 0.967 · xarajat idishi (b = 0) boshlang‘ich 2.209 → qadam 0.5, 60 qadam 0.068 / qadam 0.05 0.489 · XOR bukilishsiz 3/4, ikki ReLU 4/4

## Maʼlumot

`data/mails.csv` — asl muallifning **660 ta soxta xati** (numpy seed 0, haqiqiy xatlar emas). Bo‘lish CSV dagi `split` ustunidan olinadi (xat turining har biridan to‘rtdan biri test uchun).

| Tur | Javob | ta | To‘plam |
|---|---|---|---|
| Ish xatlari | Normal | 300 | Oson |
| Reklama spam | Spam | 120 | Oson |
| Yangiliklar | Normal | 160 | Qiyin |
| Fishing spam | Spam | 80 | Qiyin |

Ekran koordinatasi: x = havolalar soni (0–12), y (yuqori) = belgilar soni ÷ 700, z = undov belgilari soni (0–12).

## Qismlar (0-komiks + 10 ta, 40 ta replika)

| # | Qism | Sahna |
|---|---|---|
| 0 | Komiksda vaziyat | 4 kadrli komiks → xatlar nuqtaga aylanadi, koordinata to‘ri o‘sadi |
| 1 | Kirish: avval xato qilib o‘rganish natijasi | **3D** 660 xatning nuqtalar bulutti, qaror tekisligi, asosiy raqamlar |
| 2 | Ko‘paytir, qo‘sh, xato bo‘lsa tuzat (perseptron) | **3D** Poldagi qaror devori har bir xato xatda buriladi (14 marta) |
| 3 | Bitta chiziq yetmaganda | **3D** Poldagi chigallashgan qiyin xatlar, aylanishdagi xatolar soni |
| 4 | Bukilsa to‘planadi (faollashtirish funksiyasi) | Sigmoid va ReLU egri chiziqlari, XOR to‘rt holati |
| 5 | Qancha xato qilganini o‘lchab pastga tushamiz (xarajat · gradiyent tushish) | **3D** Xarajat idishi ustida dumalaydigan to‘p, qadam 0.5 / 0.05 |
| 6 | Uchinchi o‘q va o‘lchovlarni tenglashtirish (normallashtirish) | **3D** Belgilar balandligida ko‘tarilgan xatlar, asl raqamlar va standartlashtirish xarajatlari, qaror tekisligi |
| 7 | Haqiqatan o‘rgandimmi? | Ko‘rilmagan xatlardagi to‘g‘ri topish ulushi ustunlari |
| 8 | Xronologiya | **3D** Ustunli xronologiya |
| 9 | Kod va natija | Natija jadvali, kod qatorlarini ajratish |
| 10 | Xulosa va narx | **3D** Nuqtalar bulutti va qaror tekisligiga qaytish |

Oxirgi hodisa: piksel qog‘oz parchalari, 6 ta natija kartasi, Haru, AbaBot va Meva pashshasi navbat bilan xayrlashadi (AbaBot ekrani yashil).

## Papka

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Qayta yaratish

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Manba

- Asl muallif: Ahn Sangsun, «Neyron tarmoq xato qilib o‘rganadi», CC BY-NC 4.0
- Xronologiya: Cauchy 1847 (gradiyent tushish) · Rosenblatt 1958 (perseptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (teskari tarqalish) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Rasmlar: [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/) belgilar to‘plami

Litsenziya: CC BY-NC 4.0 — Ahn Sangsun, «Yordamchi Haruning 3 o‘lchovli laboratoriyasi EP.11 Xato qilib o‘rganadigan AbaBot»

---

<a id="ru"></a>

# Трёхмерная лаборатория Хару · эпизод 11 — АбаБот учится на своих ошибках

> Наносим 660 писем в пространство (ссылки, число знаков, восклицательные знаки) и смотрим, как АбаБот, который поначалу только ошибался при разделении спама, **перемножает, считает ошибку и выравнивает масштаб**.
> Оригинал: Ан Сангсун, «Нейросеть учится на своих ошибках», интерактивный разбор, часть 6 ([страница оригинала](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)). Части 1–4 пересчитаны на тех же вымышленных письмах в версии Хару.

- Страница: `index.html` (GitHub Pages, один файл)
- Персонажи: ассистентка Хару · АбаБот (ученик-классификатор писем, зелёный экран при похвале) · Исследователь-дрозофила (сомнения) · Доктор (подсказки)
- Вопрос: **сможет ли АбаБот, который только ошибался, научиться разделять спам по ошибочным письмам?**
- Опытный стенд 2 этажа: (22, 0, 10) · отдельная голограмма `perceptron`

## Язык

Этот цикл доступен на корейском оригинале и на шести языках перевода.

- Как выбрать: в верхнем меню выберите язык в поле 🌐 или в баннере 🌐 в правом нижнем углу. Выбранный язык запоминается в браузере.
- Автопереход: при первом открытии корейской страницы, если язык браузера поддерживается, страница перейдёт на соответствующую языковую версию. Адрес перевода открывается как есть.
- Чтобы открыть сразу на нужном языке, добавьте к адресу `?lang=en` (или другой код).
- Файлы языковых версий называются `имя.код_языка.html`.

<!-- i18n:langtable -->
| Язык | Файл | Открыть |
|---|---|---|
| 한국어 | `index.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Открыть](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Ключевые числа (на новых письмах)

| Ключевое число | Значение на экране | Исходное значение в коде |
|---|---|---|
| Простые письма (рабочие против рекламного спама) · перцептрон | **1.000** | 1.0 (14 исправлений, 3 круга, базовый 0.714, 105 писем в проверке) |
| Трудные письма (рассылки против фишинга) · две оси → три оси + стандартизация | **0.683 → 0.983** | 0.683 → 0.983 (базовый 0.667, 60 писем в проверке) |
| Шаг 1 · потери через 200 шагов · исходные числа → стандартизация | **9.210 → 0.136** | 9.21 → 0.136 |

Прочие значения: трудные письма, перцептрон на двух осях 0.667 (72 ошибки на 100-м круге) · исходные числа, шаг 0.000001, потери 0.476, проверка 0.667 · стандартизация, шаг 0.000001, потери 0.693, проверка 0.967 · чаша потерь (b = 0) старт 2.209 → шаг 0.5, 60 шагов 0.068 / шаг 0.05 0.489 · XOR без изгиба 3/4, два ReLU 4/4

## данные

`data/mails.csv` — **вымышленные 660 писем** из оригинала (numpy seed 0, не настоящая почта). Разбиение берётся из столбца `split` в CSV (четверть писем каждого типа — в проверку).

| Тип | Ответ | шт. | Набор |
|---|---|---|---|
| Рабочее письмо | обычное | 300 | простые |
| Рекламный спам | спам | 120 | простые |
| Рассылка | обычное | 160 | трудные |
| Фишинговый спам | спам | 80 | трудные |

Координаты экрана: x = число ссылок (0–12), y (вверх) = число знаков ÷ 700, z = число восклицательных знаков (0–12).

## Части (комикс 0 + 10 частей, 40 реплик)

| # | Часть | Сцена |
|---|---|---|
| 0 | Ситуация в комиксе | Комикс из четырёх кадров → конверты становятся точками, сетка координат растёт |
| 1 | Вступление: сначала результат после ошибок | **3D** облако из 660 писем, плоскость решения, ключевые числа |
| 2 | Перемножаем, складываем, ошибаемся — исправляем (перцептрон) | **3D** стена решения на полу поворачивается при каждой ошибке (14 раз) |
| 3 | Когда одной линии мало | **3D** трудные письма на полу перемешаны, ошибки по кругам |
| 4 | Нужно изгибать, чтобы складывать слои (функция активации) | Кривые сигмоиды и ReLU, четыре случая XOR |
| 5 | Измеряем ошибку и спускаемся (функция потерь · градиентный спуск) | **3D** шарик катится по чаше потерь, шаги 0.5 / 0.05 |
| 6 | Третья ось и выравнивание масштаба (регуляризация) | **3D** письма, поднятые по числу знаков, потери с исходными числами и со стандартизацией, плоскость решения |
| 7 | Выучили ли? | Столбики: доля правильных на новых письмах |
| 8 | Хронология | **3D** столбчатая хронология |
| 9 | Код и результаты | Таблица итогов, подсветка строк кода |
| 10 | Итоги и цена | **3D** облако точек и плоскость решения возвращаются |

Финал: пиксельные конфетти, шесть карточек результатов, Хару, АбаБот и дрозофила прощаются по очереди (экран АбаБота зелёный).

## Папка

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Сделать заново

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Источник

- Оригинал: Ан Сангсун, «Нейросеть учится на своих ошибках», CC BY-NC 4.0
- Хронология: Cauchy 1847 (градиентный спуск) · Rosenblatt 1958 (перцептрон) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (обратное распространение) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Рисунки: набор персонажей [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

Лицензия: CC BY-NC 4.0 — Ан Сангсун, «Трёхмерная лаборатория Хару, эпизод 11: АбаБот учится на своих ошибках»

---

<a id="vi"></a>

# Phòng thí nghiệm 3D của trợ lý Haru · TẬP 11 — AbaBot học bằng cách sai

> Chấm 660 email lên không gian (số liên kết, số ký tự, số dấu chấm than), xem AbaBot — vốn chỉ biết sai — học dần bằng **cách nhân, đo độ sai theo mức sai và căn chỉnh thang đo**.
> Bản gốc: Ahn Sangsun, "Mạng nơ-ron học bằng cách sai" giải thích tương tác tập 6 ([trang gốc](https://adminmrobo.github.io/deep_learning_00_neural_net_learns/)) — dùng cùng email giả để tính lại phần 1–4 theo phiên bản Haru.

- Trang: `index.html` (GitHub Pages, một tệp)
- Nhân vật: trợ lý Haru · AbaBot (robot phân loại thư đang học, màn hình chuyển xanh khi được khen) · Nhà nghiên cứu Ruồi giấm (phụ trách hoài nghi) · Tiến sĩ (gợi ý)
- Câu hỏi: **AbaBot chỉ biết sai, liệu có học phân loại thư thật không?**
- Bàn thí nghiệm tầng 2: (22, 0, 10) · hologram riêng `perceptron`

## Ngôn ngữ

Loạt bài này có bản gốc tiếng Hàn và 6 bản dịch.

- Cách chọn: chọn trong ô 🌐 ngôn ngữ trên thanh menu cùng cùng, hoặc trên banner 🌐 góc dưới bên phải. Ngôn ngữ đã chọn được trình duyệt ghi nhớ.
- Tự chuyển: khi vào trang tiếng Hàn lần đầu, nếu ngôn ngữ trình duyệt được hỗ trợ thì tự chuyển sang bản ngôn ngữ đó. Vào bằng địa chỉ bản dịch thì mở đúng bản đó.
- Thêm `?lang=en` vào cuối địa chỉ để mở thẳng bằng ngôn ngữ đó.
- Tệp bản ngôn ngữ có dạng `tên.mãngônngữ.html`.

<!-- i18n:langtable -->
| Ngôn ngữ | Tên tệp | Xem ngay |
|---|---|---|
| 한국어 | `index.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.html) |
| English | `index.en.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.en.html) |
| 中文 | `index.zh.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.zh.html) |
| 日本語 | `index.ja.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ja.html) |
| Oʻzbekcha | `index.uz.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.uz.html) |
| Русский | `index.ru.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.ru.html) |
| Tiếng Việt | `index.vi.html` | [Xem ngay](https://adminmrobo.github.io/haru_3d_neural_net_learns_01_lab/index.vi.html) |
<!-- /i18n:langtable -->

## Các con số chính (theo email chưa từng thấy)

| Con số chính | Giá trị trên màn hình | Giá trị gốc khi tái tạo mã |
|---|---|---|
| Email dễ (công việc và quảng cáo) · perceptron | **1.000** | 1.0 (sửa 14 lần, 3 vòng, đường cơ sở 0.714, kiểm tra 105 thư) |
| Email khó (bản tin và lừa đảo) · hai trục sàn → ba trục + chuẩn hóa | **0.683 → 0.983** | 0.683 → 0.983 (đường cơ sở 0.667, kiểm tra 60 thư) |
| Bước 1 · chi phí sau 200 bước · số gốc → chuẩn hóa | **9.210 → 0.136** | 9.21 → 0.136 |

Giá trị khác: email khó hai trục sàn perceptron 0.667 (vòng 100 còn sai 72 thư) · số gốc bước 0.000001 chi phí 0.476 · kiểm tra 0.667 · chuẩn hóa bước 0.000001 chi phí 0.693 · kiểm tra 0.967 · bát chi phí (b = 0) xuất phát 2.209 → bước 0.5 sau 60 bước 0.068 / bước 0.05 0.489 · XOR không gãy 3/4, hai ReLU 4/4

## Dữ liệu

`data/mails.csv` — **660 email giả** của bản gốc (numpy seed 0, không phải email thật). Chia tập dùng đúng cột `split` trong CSV (1/4 mỗi loại email dùng để kiểm tra).

| Loại | Nhãn | thư | Tập |
|---|---|---|---|
| Thư công việc | Bình thường | 300 | Dễ |
| Quảng cáo | Thư rác | 120 | Dễ |
| Bản tin | Bình thường | 160 | Khó |
| Lừa đảo | Thư rác | 80 | Khó |

Tọa độ màn hình: x = số liên kết (0~12), y (lên trên) = số ký tự ÷ 700, z = số dấu chấm than (0~12).

## Phần (phần 0 truyện tranh + 10 phần, 40 câu thoại)

| # | Phần | Cảnh |
|---|---|---|
| 0 | Tình huống qua truyện tranh | Truyện tranh 4 khung → phong bì thành điểm và lưới tọa độ lớn lên |
| 1 | Mở đầu: kết quả trước đã | **3D** đám mây 660 điểm, mặt phân định, con số chính |
| 2 | Nhân, cộng, sai thì sửa (perceptron) | **3D** bức tường phân định trên sàn xoay mỗi lần thư sai (14 lần) |
| 3 | Khi một đường thẳng không đủ | **3D** email khó quấn nhau trên sàn, số sai theo từng vòng |
| 4 | Phải bẻ cong mới chồng được (hàm kích hoạt) | Đường cong sigmoid·ReLU, bốn trường hợp XOR |
| 5 | Đo độ sai và đi xuống (chi phí · hạ gradient) | **3D** quả bóng lăn trên bát chi phí, bước 0.5 / 0.05 |
| 6 | Trục thứ ba và căn chỉnh thang đo (chuẩn hóa) | **3D** thư nâng theo số ký tự, chi phí số gốc và chuẩn hóa, mặt phân định |
| 7 | Học tốt chưa? | Cột tỉ lệ đúng với email chưa từng thấy |
| 8 | Niên biểu | **3D** niên biểu dạng cột |
| 9 | Mã và kết quả | Bảng kết quả, làm sáng dòng mã |
| 10 | Tổng kết và cái giá | **3D** quay về đám mây điểm và mặt phân định |

Kết thúc: giấy màu pixel, 6 thẻ kết quả, Haru·AbaBot·Ruồi giấm lần lượt chào (màn hình AbaBot chuyển xanh).

## Thư mục

```
index.html                 완성 페이지
data/mails.csv             가상 메일 660통 (원작 데이터)
data/nn_run.json           실험 기록 (시드 0, 두 번 실행해 같은 파일)
data/haru_lines.json       대사 · data/haru_exp.json 표정 키 · data/comic.json 만화 4장
data/sprites.json          캐릭터 팩 얼굴 (WebP data URI)
images/cover.webp          표지 (Genspark)
images/comic/              만화 4장 (Genspark)
docs/genspark_prompts.md   Genspark 그림 지시문
tools/experiment.py        실험 재현 (numpy · pandas)
tools/sprites.py           캐릭터 팩 → sprites.json (../fruitfly-lab-expressions 필요)
tools/write_lines.py       대사 → json (길이·숫자 개수·금지 표현 점검)
tools/cover.py             임시 표지
tools/page_template.html · scenes.js · comic.js · end.js · build_page.py   페이지 틀과 빌드
```

## Làm lại

```
python3 tools/experiment.py      # data/nn_run.json
python3 tools/sprites.py         # data/sprites.json
python3 tools/write_lines.py     # 대사
python3 tools/build_page.py      # index.html
```

## Nguồn

- Bản gốc: Ahn Sangsun, "Mạng nơ-ron học bằng cách sai", CC BY-NC 4.0
- Niên biểu: Cauchy 1847 (hạ gradient) · Rosenblatt 1958 (perceptron) · Minsky & Papert 1969 (Perceptrons) · Rumelhart, Hinton & Williams 1986 (lan truyền ngược) · Ioffe & Szegedy 2015 (Batch Normalization, arXiv:1502.03167)
- Hình: bộ nhân vật [fruitfly-lab-expressions](https://adminmrobo.github.io/fruitfly-lab-expressions/)

Giấy phép: CC BY-NC 4.0 — Ahn Sangsun, "Phòng thí nghiệm 3D của trợ lý Haru TẬP 11 AbaBot học bằng cách sai"
