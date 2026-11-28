"""대사 원본 → data/haru_lines.json · data/haru_exp.json · data/comic.json
화자는 표정 키로 정한다: 접두어 없음 = 조수 하루, fly_ = 초파리 연구원, jup_ = 주판봇, doc_ = 박사.
숫자는 모두 data/nn_run.json(tools/experiment.py, 시드 0)에서 온 값이다. 아래 check()가 길이·숫자 개수·금지 표현을 본다."""
import json, re

R = json.load(open("data/nn_run.json", encoding="utf-8"))
E, H2, H3, B = R["easy"], R["hard2"], R["hard3"], R["bowl"]
NR = H3["norm"]
f3 = lambda v: f"{v:.3f}"

COMIC = {
    "t": "만화로 보는 상황", "code": [],
    "img": ["c1_mailbox", "c2_sorter", "c3_numbers", "c4_grid"],
    "faces": [["f_doc"], ["f_jup", "f_haru"], ["f_haru"], ["f_fly", "f_jup"]],
    "exp": ["doc_neutral", "jup_sweat", "sparkle", "fly_think"],
    "lines": [
        "연구실 메일함이 넘쳐요. 광고에 피싱까지, 스팸이 잔뜩 섞여 있어요.",
        "딸깍! 오늘부터 제가 메일을 가를게요. …앗, 첫 통부터 틀렸어요.",
        "링크 몇 개, 느낌표 몇 개, 글자 몇 자. 숫자가 셋이면 공간의 점이에요!",
        "틀리기만 하는 주판봇이 정말 배울 수 있어요? 끝까지 지켜볼게요.",
    ],
    "alt": "만화 4장: 박사의 연구실 메일함에서 봉투가 쏟아져 박사가 머리를 긁는 장면, 빨강·파랑 상자 앞에서 주판봇이 봉투를 잘못 넣고 땀을 흘리는 장면, 봉투를 들어 올린 하루 주위로 링크·글자·느낌표 아이콘이 떠오르는 장면, 봉투가 빨강·파랑 점이 되어 x·y·z 좌표 축 사이로 떠오르는 장면",
}

PARTS = [
    ("인트로: 틀리면서 배운 결과부터", [], [
        ("happy", "안녕하세요, 조수 하루예요. 오늘은 주판봇이 틀리면서 배우는 날이에요."),
        ("point", f"메일 {len(R['rows'])}통을 (링크, 글자 수, 느낌표) 좌표에 찍었어요. 빨강이 스팸이에요."),
        ("jup_proud", f"결과부터요! 쉬운 메일은 시험 {f3(E['test'])}, 어려운 메일은 {f3(H3['test'])}까지 맞혔어요."),
        ("fly_think", "처음엔 틀리기만 했다면서요. 그 사이에 무슨 일이 있었는지 볼래요."),
    ]),
    ("곱하고, 더하고, 틀리면 고친다 (퍼셉트론)", [1, 3, 4], [
        ("neutral", "주판봇의 판정은 간단해요. 링크와 느낌표에 무게를 곱해서 더해요."),
        ("point", "합이 0보다 크면 스팸, 아니면 정상. 바닥에 그은 선 하나가 그 기준이에요."),
        ("jup_sweat", "제 첫 선은 거꾸로였어요. 링크가 적을수록 스팸이라고 봤거든요."),
        ("point", f"틀린 메일이 나오면 그쪽으로 선을 조금 돌려요. 모두 {E['n_fix']}번 고쳤어요."),
        ("jup_sparkle", f"처음 보는 메일 시험도 {f3(E['test'])}! 기준선은 {f3(E['base'])}였어요."),
    ]),
    ("선 하나로 안 될 때", [1, 5], [
        ("fly_point", "그럼 어려운 메일도 해 봐요. 뉴스레터와 피싱 스팸이에요."),
        ("surprise", "바닥에서 보면 둘이 뒤엉켜 있어요. 선 하나로는 못 갈라요."),
        ("jup_sweat", f"고치고 또 고쳐도 마지막 바퀴에 {H2['perc_err'][-1]}통을 틀렸어요."),
        ("think", f"시험은 {f3(H2['perc_test'])}. '전부 정상'이라고만 답한 기준선과 같아요."),
    ]),
    ("꺾여야 쌓인다 (활성화 함수)", [6, 7], [
        ("doc_point", "박사예요. 점수를 그대로 넘기지 말고 한 번 꺾어 보세요."),
        ("point", "시그모이드는 점수를 0~1 사이 확률로 접어요. 언덕처럼 S자예요."),
        ("neutral", "ReLU는 0보다 작으면 0, 크면 그대로예요. 무릎처럼 한 번 꺾여요."),
        ("think", "꺾임이 없으면 층을 아무리 쌓아도 결국 선 하나예요. XOR도 못 풀어요."),
        ("cheer", "ReLU 뉴런 두 개를 쌓으니 XOR 네 경우를 모두 맞혔어요!"),
    ]),
    ("틀린 정도를 재고 내려간다 (비용 · 경사하강)", [8, 9], [
        ("neutral", "이제 얼마나 틀렸는지 숫자 하나로 재요. 그게 비용이에요."),
        ("point", "무게 두 개를 바닥에, 비용을 높이로 놓으면 그릇 모양이 돼요."),
        ("jup_point", f"거꾸로 된 무게에서 출발하면 비용이 {f3(B['balls']['0.5']['cost'][0])}예요. 비탈 아래로 한 걸음씩!"),
        ("surprise", f"보폭 0.5로 내려가니 비용이 {f3(B['balls']['0.5']['cost'][-1])}까지 줄었어요."),
        ("fly_think", f"보폭 0.05면요? 같은 걸음에 {f3(B['balls']['0.05']['cost'][-1])}, 아직 그릇 중턱이네요."),
    ]),
    ("세 번째 축과 눈금 맞추기 (정규화)", [10, 11, 2], [
        ("doc_proud", "어려운 메일은 글자 수를 보세요. 위쪽 축으로 올려 봐요."),
        ("sparkle", "뉴스레터는 길고 피싱은 짧아요! 높이에서 갈라지네요."),
        ("jup_sweat", "그런데 글자 수는 수천, 링크는 열 개 안팎이에요. 눈금이 너무 달라요."),
        ("surprise", f"그대로 학습하면 200걸음 뒤 비용이 {f3(NR['raw_1']['final'])}. 오히려 튀었어요."),
        ("point", "평균을 빼고 표준편차로 나눠 눈금을 맞춰요. 이게 표준화예요."),
        ("cheer", f"같은 보폭으로 비용 {f3(NR['std_1']['final'])}, 시험 {f3(H3['test'])}이에요!"),
    ]),
    ("잘 배웠나? (처음 보는 메일로)", [12], [
        ("fly_think", "정말 배운 거 맞아요? 처음 보는 메일로만 따져 볼래요."),
        ("point", f"어려운 메일을 바닥 두 축만으로 가르면 {f3(H2['gd_test'])}이었어요."),
        ("jup_proud", f"글자 수를 더하고 표준화까지 하면 {f3(H3['test'])}! 딸깍딸깍!"),
        ("fly_happy", "기준선을 확실히 넘었네요. 주판봇 화면이 초록이에요. 이번엔 믿을게요."),
    ]),
    ("연표 (출처 · 역사)", [], [
        ("jup_point", "경사하강은 1847년 코시, 퍼셉트론은 1958년 로젠블랫이에요."),
        ("fly_point", "1969년 XOR 문제가 짚였고, 1986년 역전파가 층 쌓기의 길을 열었어요."),
    ]),
    ("코드와 결과", [], [
        ("jup_proud", "핵심은 곱하고 더하는 줄, 틀리면 고치는 줄, 눈금 맞추는 줄이에요."),
        ("point", "결과를 한 표에 모았어요. 줄마다 해당 코드가 켜져요."),
    ]),
    ("정리와 대가", [], [
        ("cheer", "곱해서 판정하고, 틀린 만큼 재고, 눈금을 맞춰요. 신경망의 세 가지 일이에요."),
        ("fly_think", "대가도 있어요. 틀려 볼 메일이 많아야 하고, 쓸 축도 잘 골라야 해요."),
        ("wink", "다음 실험에서 또 만나요. 주판봇, 수고했어요!"),
    ]),
]

BANNED = ["사다리", "관통", "칸", "완벽", "무조건", "수포자", "통포자"]   # 지침서 5.3 금지 표현 (낱말을 그대로 적지 않으려고 유니코드로)
def check():
    n, bad = 0, []
    for t, _, ls in PARTS:
        for ex, s in ls:
            n += 1
            nums = re.findall(r"\d[\d,]*\.?\d*", s)
            if len(s) > 66: bad.append(("길이", len(s), s))
            if len(nums) > 2: bad.append(("숫자", nums, s))
            for w in BANNED:
                if w in s: bad.append(("금지", w, s))
    for s in COMIC["lines"]:
        for w in BANNED:
            if w in s: bad.append(("금지", w, s))
    return n, bad

n, bad = check()
print("대사", n, "개 (+ 만화 4) · 점검", bad or "통과")
json.dump([{"t": t, "code": c, "lines": [[s, s] for _, s in ls]} for t, c, ls in PARTS],
          open("data/haru_lines.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump([[e for e, _ in ls] for _, _, ls in PARTS], open("data/haru_exp.json", "w"))
json.dump(COMIC, open("data/comic.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
