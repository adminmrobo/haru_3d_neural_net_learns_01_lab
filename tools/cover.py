"""임시 표지 images/cover.webp (960×540) — 캐릭터 팩 그림만 붙여 만든다(새로 그린 인물 없음).
Genspark로 16비트 픽셀아트 표지를 만들면 같은 이름으로 바꿔 넣는다(README의 이미지 프롬프트)."""
from PIL import Image, ImageDraw
SRC = "../fruitfly-lab-expressions/images/"
W, H, S = 960, 540, 4                    # 4픽셀 단위로 그려 픽셀풍을 맞춘다
im = Image.new("RGB", (W, H), (251, 250, 247)); d = ImageDraw.Draw(im)
ox, oy = 470, 420                        # 원점
X, Y, Z = (230, -58), (0, -250), (-200, -92)   # 축 방향 (화면)
def P(a, b, c): return (ox + a * X[0] / 12 + c * Z[0] / 12, oy + a * X[1] / 12 + b * Y[1] / 12 + c * Z[1] / 12)
def snap(p): return (round(p[0] / S) * S, round(p[1] / S) * S)
for i in range(13):                      # 바닥 격자
    col = (214, 220, 230) if i % 2 == 0 else (232, 236, 242)
    d.line([snap(P(i, 0, 0)), snap(P(i, 0, 12))], fill=col, width=S // 2)
    d.line([snap(P(0, 0, i)), snap(P(12, 0, i))], fill=col, width=S // 2)
import json                              # 점구름: 실험 기록의 메일 660통 (링크, 글자 수 ÷ 700, 느낌표), 빨강 스팸 · 파랑 정상
R = json.load(open("data/nn_run.json"))["rows"]
for i, r in sorted(enumerate(R), key=lambda t: t[1][0] + t[1][1] * .3):
    j1, j2 = ((i * 7919) % 101 / 101 - .5) * .6, ((i * 104729) % 97 / 97 - .5) * .6
    x, y = snap(P(r[0] + j1, r[2] / 700, r[1] + j2)); col = (228, 87, 46) if r[3] else (31, 143, 214)
    d.rectangle([x - 3, y - 3, x + 3, y + 3], fill=col, outline=(24, 32, 44))
for e, col in (((12.8, 0, 0), (228, 87, 46)), ((0, 11, 0), (42, 157, 111)), ((0, 0, 13), (31, 143, 214))):
    d.line([snap(P(0, 0, 0)), snap(P(*e))], fill=col, width=S * 2)
for name, box in (("haru/E19_sparkle_eyes", (16, 330, 196)), ("fruitfly/E09_thinking", (740, 30, 190)), ("jupanbot/E16_proud", (740, 300, 200))):
    f = Image.open(SRC + name + ".png").convert("RGBA"); f.thumbnail((box[2], box[2] * 2), Image.LANCZOS)
    bg = Image.new("RGBA", f.size, (251, 250, 247, 255)); bg.alpha_composite(f); im.paste(bg.convert("RGB"), (box[0], box[1]))
d.rectangle([0, 0, W - 1, H - 1], outline=(24, 32, 44), width=S)
im.save("images/cover.webp", "WEBP", quality=82, method=6); print("cover")
