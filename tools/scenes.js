/* ---------- EP.11 장면: 신경망은 틀리면서 배운다 (파트 1~10) ----------
   모든 점·선·그릇·곡선은 실험 기록 D(tools/experiment.py, 시드 0)에서 온 값으로 그린다.
   화면 좌표: x = 링크 수(0~12), y(위) = 글자 수 ÷ 700, z = 느낌표 수(0~12). 점이 겹치지 않게 ±0.3 안에서 정해진 만큼 흔든다. */
const ROWS=D.rows, EASY=ROWS.filter(r=>!r[4]), HARD=ROWS.filter(r=>r[4]);
const CH=v=>v/700, JIT=i=>(((i*7919)%101)/101-.5)*.6, JIT2=i=>(((i*104729)%97)/97-.5)*.6;
ROWS.forEach((r,i)=>{r.jx=JIT(i);r.jz=JIT2(i)});
const FACES={};["f_haru","f_fly","f_jup","f_doc","f_jup_happy"].forEach(k=>{const im=new Image();im.src=HARU[k];FACES[k]=im});
const f3=v=>v.toFixed(3);
const NARROW=()=>W<560;
const sig=z=>1/(1+Math.exp(-z));
const ES=D.easy, H2=D.hard2, H3=D.hard3, BW=D.bowl;
const spamCol=r=>r[3]?C.plain:C.drop;
const KIND=["업무 메일","광고 스팸","뉴스레터","피싱 스팸"];

/* 카메라: 상자 가운데를 보며 천천히 흔들림 */
function cam(o={}){const s=Math.min(W*(o.wk||1),H)/(o.k||(W<560?24.5:21));return cam3((o.cx??W/2),(o.cy??H*.56),s,o.T||0,{yaw:o.yaw??.78,pit:o.pit??.42,center:o.center||[6,4,6],dist:o.dist||70})}
/* 축 세 개: 이름표·눈금 */
function axesN(pr,ax,o={}){const L=[12,ax[1].len||10.5,12];c.lineWidth=1;
  for(let i=0;i<=12;i++){const maj=i%2===0;c.strokeStyle=C.grid;c.globalAlpha=(maj?.9:.45)*(o.al??1);let a=pr(i,0,0),b=pr(i,0,12);c.beginPath();c.moveTo(a[0],a[1]);c.lineTo(b[0],b[1]);c.stroke();a=pr(0,0,i);b=pr(12,0,i);c.beginPath();c.moveTo(a[0],a[1]);c.lineTo(b[0],b[1]);c.stroke()}c.globalAlpha=1;
  const k=o.grow??1;
  ax.forEach((A,j)=>{if(A.hide)return;const e=[0,0,0];e[j]=(L[j]+1.6)*k;const o0=pr(0,0,0),p=pr(...e),col=[C.X,C.Y,C.Z][j];c.globalAlpha=A.al??1;c.strokeStyle=col;c.lineWidth=2.6;c.beginPath();c.moveTo(o0[0],o0[1]);c.lineTo(p[0],p[1]);c.stroke();
    const e2=e.slice();e2[j]-=.8;const q=pr(...e2),ang=Math.atan2(p[1]-q[1],p[0]-q[0]);c.fillStyle=col;c.beginPath();c.moveTo(p[0],p[1]);c.lineTo(p[0]-9*Math.cos(ang-.4),p[1]-9*Math.sin(ang-.4));c.lineTo(p[0]-9*Math.cos(ang+.4),p[1]-9*Math.sin(ang+.4));c.fill();
    if(k>=.98){const lx=p[0]+16*Math.cos(ang),ly=p[1]+16*Math.sin(ang);txt(A.name,lx,ly+(j===1?-4:10),{a:"center",s:NARROW()?11:13,w:800,col})}
    (A.ticks||[]).forEach(([v,s])=>{const t=[0,0,0];t[j]=v;const P=pr(...t);txt(s,P[0]+(j===1?-8:0),P[1]+(j===1?4:15),{a:j===1?"right":"center",s:9,mono:1,w:600,col,al:.9})});c.globalAlpha=1});
  const o0=pr(0,0,0);txt("(0, 0, 0)",o0[0]-6,o0[1]+16,{a:"right",s:10,mono:1,w:600,col:C.mute,al:o.al??1})}
const TKL=[[0,"0"],[4,"4"],[8,"8"],[12,"12개"]],TKC=[[2,"1,400"],[4,"2,800"],[6,"4,200"],[8,"5,600"],[10,"7,000자"]],TKE=[[0,"0"],[4,"4"],[8,"8"],[12,"12개"]];
const AX3=[{name:"x 링크",ticks:TKL},{name:"y 글자 수",ticks:TKC,len:10.5},{name:"z 느낌표",ticks:TKE}];
const AXF=[{name:"x 링크",ticks:TKL},{name:"",hide:1},{name:"z 느낌표",ticks:TKE}];
/* 점: 깊이 순서로 */
function dots(pts){pts.map(p=>({p,s:p.pr})).sort((a,b)=>a.s[2]-b.s[2]).forEach(({p,s})=>{c.globalAlpha=p.al??1;c.beginPath();c.arc(s[0],s[1],p.r||3.2,0,7);c.fillStyle=p.col;c.fill();if(p.ring){c.strokeStyle=p.ring;c.lineWidth=2;c.stroke()}c.globalAlpha=1})}
function poly(pr,P,fill,stroke,al=1,lw=1){const q=P.map(v=>pr(...v));c.beginPath();q.forEach((s,i)=>i?c.lineTo(s[0],s[1]):c.moveTo(s[0],s[1]));c.closePath();c.globalAlpha=al;if(fill){c.fillStyle=fill;c.fill()}c.globalAlpha=Math.min(1,al*1.6);if(stroke){c.strokeStyle=stroke;c.lineWidth=lw;c.stroke()}c.globalAlpha=1}
function line3(pr,a,b,col,lw=1.5,dash){const A=pr(...a),B=pr(...b);c.save();if(dash)c.setLineDash(dash);c.strokeStyle=col;c.lineWidth=lw;c.beginPath();c.moveTo(A[0],A[1]);c.lineTo(B[0],B[1]);c.stroke();c.restore()}
function chips(list,y){const NW=NARROW();let x=12;list.forEach(([a,b,col])=>{c.font=`800 ${NW?11:13}px ui-monospace,Menlo,monospace`;const w1=c.measureText(a).width;c.font=`600 ${NW?9:11}px system-ui`;const w2=c.measureText(b).width,w=w1+w2+22;
  if(x+w>W-8){x=12;y+=NW?26:30}rr(x,y,w,NW?22:26,6);c.fillStyle=C.panel;c.fill();c.strokeStyle=col;c.lineWidth=1.4;c.stroke();txt(a,x+8,y+(NW?15:18),{s:NW?11:13,w:800,mono:1,col});txt(b,x+14+w1,y+(NW?15:17),{s:NW?9:11,w:600,col:C.mute});x+=w+8})}
const KEY=()=>[[f3(ES.test),"쉬운 메일 · 퍼셉트론",C.sum],[`${f3(H2.gd_test)} → ${f3(H3.test)}`,"어려운 메일 · 두 축 → 세 축+표준화",C.plain],[`${f3(H3.norm.raw_1.final)} → ${f3(H3.norm.std_1.final)}`,"비용 · 원래 숫자 → 표준화",C.drop]];
function face(k,x,y,r,col,al=1){const fi=FACES[k];c.globalAlpha=al;c.save();c.beginPath();c.arc(x,y,r,0,7);c.fillStyle="#fff";c.fill();if(fi.complete&&fi.naturalWidth){c.clip();c.drawImage(fi,x-r,y-r,2*r,2*r)}c.restore();c.strokeStyle=col;c.lineWidth=3;c.beginPath();c.arc(x,y,r,0,7);c.stroke();c.globalAlpha=1}

/* 점 위치: lift = 0 이면 바닥(글자 수 무시), 1 이면 글자 수 높이 */
const posOf=(r,lift)=>[r[0]+r.jx,CH(r[2])*lift,r[1]+r.jz];
/* 바닥의 판정선: w1·(링크−μ1)/σ1 + w2·(느낌표−μ2)/σ2 + b = 0 → 상자 [0,12]² 안의 두 끝점 */
function floorLine(w,b,mu,sd){const A=w[0]/sd[0],Bq=w[1]/sd[1],K=b-w[0]*mu[0]/sd[0]-w[1]*mu[1]/sd[1],pts=[];
  [[0,null],[12,null],[null,0],[null,12]].forEach(([x,z])=>{if(x!==null&&Math.abs(Bq)>1e-9){const zz=-(A*x+K)/Bq;if(zz>=-1e-6&&zz<=12+1e-6)pts.push([x,zz])}if(z!==null&&Math.abs(A)>1e-9){const xx=-(Bq*z+K)/A;if(xx>=-1e-6&&xx<=12+1e-6)pts.push([xx,z])}});
  return{pts:pts.slice(0,2),side:(x,z)=>A*x+Bq*z+K}}
/* 판정선을 세운 벽 + 스팸 쪽 바닥을 옅게 칠하기 */
function wall(pr,w,b,mu,sd,o={}){const L=floorLine(w,b,mu,sd),h=o.h??3;
  if(o.tint!==false)for(let i=0;i<24;i++)for(let j=0;j<24;j++){const x=i*.5+.25,z=j*.5+.25;if(L.side(x,z)>=0)poly(pr,[[i*.5,0,j*.5],[i*.5+.5,0,j*.5],[i*.5+.5,0,j*.5+.5],[i*.5,0,j*.5+.5]],C.plain,null,.1*(o.al??1))}
  if(L.pts.length<2)return;const[a,bq]=L.pts;poly(pr,[[a[0],0,a[1]],[bq[0],0,bq[1]],[bq[0],h,bq[1]],[a[0],h,a[1]]],o.col||C.sum,o.col||C.sum,.22*(o.al??1),1.6);line3(pr,[a[0],0,a[1]],[bq[0],0,bq[1]],o.col||C.sum,3)}
/* 세 축 판정면: 글자 수 = 링크·느낌표의 함수 (거의 평평한 판) */
function charsOn(l,e){const w=H3.w,mu=H3.mu,sd=H3.sd,zc=-(H3.b+w[1]*(l-mu[1])/sd[1]+w[2]*(e-mu[2])/sd[2])/w[0];return mu[0]+sd[0]*zc}
function sheet(pr,al=1){const P=[[0,0],[12,0],[12,12],[0,12]].map(([l,e])=>[l,Math.max(0,CH(charsOn(l,e))),e]);poly(pr,P,C.sum,C.sum,.2*al,1.8);
  for(let i=0;i<=6;i++){const t=i*2;line3(pr,[t,CH(charsOn(t,0)),0],[t,CH(charsOn(t,12)),12],C.sum,.6);line3(pr,[0,CH(charsOn(0,t)),t],[12,CH(charsOn(12,t)),t],C.sum,.6)}}

/* ---------- 1 인트로: 결과부터 ---------- */
function s1(si,f,T){const NW=NARROW(),pr=cam({T});const grow=si===0?ease(f*1.4):1;axesN(pr,AX3,{grow});
  const n=si===0?Math.floor(ROWS.length*ease(f*1.2)):ROWS.length;
  dots(ROWS.slice(0,n).map(r=>({pr:pr(...posOf(r,1)),col:si>=1?spamCol(r):C.off,r:NW?2.1:2.8,al:.85})));
  if(si>=2)sheet(pr,si===2?ease(f*1.5):1);
  if(si>=1)badge(`메일 ${ROWS.length}통 · 빨강 스팸 · 파랑 정상`,W/2,H-16,{s:NW?11:13,col:C.ink});
  if(si>=2)chips(KEY(),10)}

/* ---------- 2 곱하고, 더하고, 틀리면 고친다 ---------- */
function s2(si,f,T){const NW=NARROW(),pr=cam({T,pit:.78,yaw:.62,center:[6,0,6],k:NW?20:17});axesN(pr,AXF);
  const fx=ES.fixes,st=ES.start;let w=st.w,b=st.b,hl=null,k=-1;
  if(si===3){k=Math.min(fx.length-1,Math.floor(f*fx.length*1.15));w=fx[k].w;b=fx[k].b;hl=fx[k]}else if(si>=4){w=ES.w;b=ES.b}
  if(si>=1)wall(pr,w,b,ES.mu,ES.sd,{h:2.5,col:si===2?C.plain:C.sum});
  dots(EASY.filter(r=>!r[5]||si>=4).map(r=>({pr:pr(...posOf(r,0)),col:spamCol(r),r:NW?2.2:3,al:r[5]?.95:.7,ring:si>=4&&r[5]?C.ink:null})));
  if(hl){const P=pr(hl.mail[0],0,hl.mail[1]);c.beginPath();c.arc(P[0],P[1],11,0,7);c.strokeStyle=C.sum;c.lineWidth=3;c.stroke();badge(`${k+1}번째 고침 · 바퀴 ${hl.ep+1}`,P[0],P[1]-24,{s:NW?11:12,col:C.sum})}
  /* 판정식 패널 */const pw=NW?W-24:300,px=12,py=12;panel(px,py,pw,NW?46:58);
  txt("점수 = w1·링크 + w2·느낌표 + b",px+10,py+(NW?18:22),{s:NW?11:13,w:800,mono:1,col:C.ink});
  txt(`w1 ${w[0].toFixed(2)} · w2 ${w[1].toFixed(2)} · b ${b.toFixed(2)}  → 0 이상이면 스팸`,px+10,py+(NW?36:44),{s:NW?9:11,mono:1,w:600,col:si===2?C.plain:C.mute});
  if(si===2)badge("첫 선: 거꾸로 (링크가 적을수록 스팸)",W/2,H-16,{s:NW?11:13,col:C.plain});
  if(si>=4){badge(`처음 보는 ${ES.n_test}통 · ${f3(ES.test)} (기준선 ${f3(ES.base)})`,W/2,H-16,{s:NW?11:13,col:C.sum});
    const r=NW?18:24;face("f_jup_happy",W-r-16,r+16+(NW?44:0),r,C.Y);txt("초록!",W-r*2-22,r+20+(NW?44:0),{a:"right",s:12,w:800,col:C.Y})}
  if(si===3&&!NW){const x=W-170,y=H-110,m=chart(x,y,158,96,{xr:[1,3],yr:[0,14],xt:[1,2,3],yt:[0,7,14],title:"바퀴마다 틀린 메일",pl:28});pline(m,[1,2,3],ES.epoch_err,C.plain,2.2,{dots:1})}}

/* ---------- 3 선 하나로 안 될 때 ---------- */
function s3(si,f,T){const NW=NARROW(),pr=cam({T,pit:.78,yaw:.62,center:[6,0,6],k:NW?20:17});axesN(pr,AXF);
  const a=si===0?ease(f*1.3):1;
  dots(EASY.map(r=>({pr:pr(...posOf(r,0)),col:C.off,r:NW?1.6:2,al:.35*(1-a)})));
  dots(HARD.map(r=>({pr:pr(...posOf(r,0)),col:spamCol(r),r:NW?2.3:3.1,al:.85*a})));
  if(si>=1)badge("뉴스레터(파랑) · 피싱(빨강) — 바닥에선 뒤엉킴",W/2,20,{s:NW?11:13,col:C.ink});
  if(si>=2){const w=NW?170:230,h=NW?96:120,x=W-w-12,y=H-h-(NW?36:14),n=si===2?Math.max(2,Math.floor(H2.perc_err.length*ease(f*1.3))):H2.perc_err.length;
    const m=chart(x,y,w,h,{xr:[1,100],yr:[0,120],xt:[1,50,100],yt:[0,60,120],title:"바퀴마다 틀린 메일 (학습 180통)",pl:30});
    pline(m,H2.perc_err.slice(0,n).map((_,i)=>i+1),H2.perc_err.slice(0,n),C.plain,1.6);if(n>=100)txt(`${H2.perc_err[99]}통`,m.X(100)-2,m.Y(H2.perc_err[99])-6,{a:"right",s:11,mono:1,w:800,col:C.plain})}
  if(si>=3)badge(`시험 ${f3(H2.perc_test)} = 기준선 ${f3(H2.base)}`,NW?W/2:W*.3,H-16,{s:NW?11:13,col:C.plain})}

/* ---------- 4 꺾여야 쌓인다 ---------- */
function s4(si,f,T){const NW=NARROW(),two=W>=620,cw=two?(W-36)/2:W-24,ch=two?H-60:(H-48)/2;
  const draw=(x,y,kind,al)=>{const m=chart(x,y,cw,ch,{xr:[-4,4],yr:kind==="sig"?[0,1]:[-1,4],xt:[-4,-2,0,2,4],yt:kind==="sig"?[0,.5,1]:[0,2,4],title:kind==="sig"?"시그모이드: 점수 → 확률":"ReLU: 0보다 작으면 0",pl:30});
    const xs=[],ys=[],xl=[],yl=[];for(let i=0;i<=80;i++){const z=-4+i*.1;xs.push(z);ys.push(kind==="sig"?sig(z):Math.max(0,z));if(kind==="sig"||z>=-1){xl.push(z);yl.push(kind==="sig"?Math.min(1,Math.max(0,.5+z/8)):z)}}
    pline(m,xl,yl,C.dash,1.4,{dash:1,al:.7});pline(m,xs,ys.map((v,i)=>i<=80*Math.min(1,al*1.3)?v:NaN),kind==="sig"?C.drop:C.plain,2.8);
    if(kind==="sig")D.sigmoid_pts.forEach(([z,p])=>{c.beginPath();c.arc(m.X(z),m.Y(p),3.5,0,7);c.fillStyle=C.drop;c.fill();txt(p.toFixed(3),m.X(z)+(z>=4?-36:5),m.Y(p)+(p>.5?14:-6),{s:9,mono:1,col:C.mute})});
    txt("점선: 꺾지 않고 그대로",m.bx+6,m.by+m.bh-6,{s:9,col:C.mute});return m};
  if(si<=2){draw(12,12,"sig",si===0?ease(f*1.4):1);if(si===2){if(two)draw(24+cw,12,"relu",ease(f*1.4));else draw(12,24+ch,"relu",ease(f*1.4))}return}
  /* XOR: 네 경우 */const X=D.xor,cases=[[0,0],[1,0],[0,1],[1,1]],ans=[0,1,1,0],cols=two?2:1;
  [["none","꺾임 없음: 층을 쌓아도 직선",X.none],["relu","ReLU 두 개: h1 − 2·h2",X.relu]].forEach(([k,title,R],j)=>{if(si===3&&j===1)return;if(si===4&&j===1&&f<.15)return;
    const x=two?12+j*(cw+12):12,y=two?12:12+j*(ch+12),w=cw,h=ch,al=si===4&&j===1?ease((f-.15)*2):1;panel(x,y,w,h);txt(title,x+10,y+20,{s:NW?11:13,w:800,col:k==="relu"?C.sum:C.mute,al});
    const s=Math.min(w*.32,h*.5),ox=x+w*.3-s/2,oy=y+h*.58-s/2;c.strokeStyle=C.grid;c.lineWidth=1;c.strokeRect(ox,oy,s,s);
    cases.forEach(([a,b],i)=>{const px=ox+a*s,py=oy+s-b*s,ok=R.pred[i]===ans[i];c.globalAlpha=al;c.beginPath();c.arc(px,py,9,0,7);c.fillStyle=ans[i]?C.plain:C.drop;c.fill();c.globalAlpha=1;
      txt(`(${a},${b})`,px,py+(b?-14:24),{a:"center",s:10,mono:1,col:C.mute,al})});
    R.pred.forEach((p,i)=>{const ok=p===ans[i];txt(`(${cases[i]}) 출력 ${R.out[i].toFixed(0)} → ${p} ${ok?"✓":"✗"}`,x+w*.56,y+46+i*(NW?16:20),{s:NW?9:11,mono:1,w:700,col:ok?C.Y:C.plain,al})});
    const nOk=R.pred.filter((p,i)=>p===ans[i]).length;badge(`${nOk} / 4 맞힘`,x+w*.72,y+h-20,{s:NW?11:13,col:nOk===4?C.Y:C.plain,al})})}

/* ---------- 5 틀린 정도를 재고 내려간다: 비용 그릇 ---------- */
const GR=BW.grid,JM=Math.max(...BW.J.flat()),BX=v=>(v+2)*1.5,BY=v=>v/JM*10;
function s5(si,f,T){const NW=NARROW(),pr=cam({T,center:[6,3,6],pit:.55,yaw:.95,k:NW?19:15.5});
  axesN(pr,[{name:"w1 (링크)",ticks:[[3,"0"],[6,"2"],[9,"4"],[12,"6"]]},{name:"비용 J",ticks:[[BY(1),"1"],[BY(2),"2"],[BY(3),"3"]],len:10.5},{name:"w2 (느낌표)",ticks:[[3,"0"],[6,"2"],[9,"4"],[12,"6"]]}],{al:si===0?ease(f*1.5):1});
  if(si===0&&f<.25){badge("비용 = 얼마나 틀렸나를 숫자 하나로",W/2,H/2,{s:NW?12:14,col:C.sum});return}
  const a=si===0?ease((f-.25)*2):si===1?1:1;
  /* 그릇: 격자 선 (높이 = 비용, 색 = 낮을수록 금색) */
  for(let j=0;j<GR.length;j+=2)for(let i=0;i<GR.length-1;i++){const v=BW.J[j][i];line3(pr,[BX(GR[i]),BY(v),BX(GR[j])],[BX(GR[i+1]),BY(BW.J[j][i+1]),BX(GR[j])],mix(C.sum,C.dash,Math.min(1,v/1.5)),1);}
  for(let i=0;i<GR.length;i+=2)for(let j=0;j<GR.length-1;j++){const v=BW.J[j][i];line3(pr,[BX(GR[i]),BY(v),BX(GR[j])],[BX(GR[i]),BY(BW.J[j+1][i]),BX(GR[j+1])],mix(C.sum,C.dash,Math.min(1,v/1.5)),1)}
  if(si===1)badge("b는 0으로 묶고 무게 둘만 움직여요",W/2,H-16,{s:NW?11:13,col:C.mute});
  const J=(w1,w2)=>{const fi=(w1+2)/.25,fj=(w2+2)/.25,i=Math.max(0,Math.min(31,Math.floor(fi))),j=Math.max(0,Math.min(31,Math.floor(fj))),u=fi-i,v=fj-j;return(BW.J[j][i]*(1-u)+BW.J[j][i+1]*u)*(1-v)+(BW.J[j+1][i]*(1-u)+BW.J[j+1][i+1]*u)*v};
  const ball=(eta,col,prog)=>{const p=BW.balls[eta].path,n=Math.max(1,Math.floor(p.length*prog));for(let i=1;i<n;i++)line3(pr,[BX(p[i-1][0]),BY(BW.balls[eta].cost[i-1])+.05,BX(p[i-1][1])],[BX(p[i][0]),BY(BW.balls[eta].cost[i])+.05,BX(p[i][1])],col,2.2);
    const q=p[n-1],P=pr(BX(q[0]),BY(BW.balls[eta].cost[n-1])+.15,BX(q[1]));c.beginPath();c.arc(P[0],P[1],7,0,7);c.fillStyle=col;c.fill();c.strokeStyle=C.ink;c.lineWidth=1.5;c.stroke();return[P,BW.balls[eta].cost[n-1]]};
  if(si>=2){const[P,v]=ball("0.5",C.plain,si===2?ease(f*1.2):1);txt(`보폭 0.5 · ${f3(v)}`,P[0]+10,P[1]-8,{s:12,mono:1,w:800,col:C.plain})}
  if(si===2&&f<.3){const s=pr(BX(BW.w0[0]),BY(BW.balls["0.5"].cost[0]),BX(BW.w0[1]));badge(`출발 비용 ${f3(BW.balls["0.5"].cost[0])}`,s[0],s[1]-26,{s:NW?11:12,col:C.plain})}
  if(si>=4){const[P,v]=ball("0.05",C.drop,ease(f*1.2));txt(`보폭 0.05 · ${f3(v)}`,P[0]+10,P[1]+16,{s:12,mono:1,w:800,col:C.drop})}
  if(si>=3&&!NW){const x=W-200,y=H-120,m=chart(x,y,188,108,{xr:[0,60],yr:[0,2.4],xt:[0,30,60],yt:[0,1,2],title:"걸음마다 비용",pl:26});
    pline(m,BW.balls["0.5"].cost.map((_,i)=>i),BW.balls["0.5"].cost,C.plain,2);if(si>=4)pline(m,BW.balls["0.05"].cost.map((_,i)=>i),BW.balls["0.05"].cost,C.drop,2)}}

/* ---------- 6 세 번째 축과 눈금 맞추기 ---------- */
function s6(si,f,T){const NW=NARROW();
  if(si<=2){const pr=cam({T});axesN(pr,AX3,{al:1});const lift=si===0?ease(f*1.3):1;
    dots(HARD.map(r=>({pr:pr(...posOf(r,lift)),col:spamCol(r),r:NW?2.3:3,al:.85})));
    if(si>=1)badge("뉴스레터는 높이 · 피싱은 낮게",W/2,20,{s:NW?11:13,col:C.ink});
    if(si===2){const w=NW?W-24:280,x=12,y=H-(NW?70:84);panel(x,y,w,NW?58:72);const sc=H3.scale;
      txt(`글자 수 ${sc.chars[0].toLocaleString()} ~ ${sc.chars[1].toLocaleString()}자`,x+10,y+22,{s:NW?11:13,w:800,mono:1,col:C.Y});txt(`링크 ${sc.links[0]} ~ ${sc.links[1]}개`,x+10,y+(NW?42:48),{s:NW?11:13,w:800,mono:1,col:C.X});
      txt("눈금이 수백 배 차이",x+w-10,y+(NW?42:48),{a:"right",s:NW?10:11,w:700,col:C.plain})}
    return}
  if(si===3){const x=12,y=12,w=W-24,h=H-24,N=H3.norm,m=chart(x,y,w,h,{xr:[0,200],yr:[0,20],xt:[0,50,100,150,200],yt:[0,5,10,15,20],title:"200걸음 동안 비용 (보폭 1)",pl:34});
    const xs=N.raw_1.cost.map((_,i)=>i*5),pr2=ease(f*1.3),n=Math.max(2,Math.floor(xs.length*pr2));
    pline(m,xs.slice(0,n),N.raw_1.cost.slice(0,n),C.plain,2);pline(m,xs.slice(0,n),N.std_1.cost.slice(0,n),C.drop,2.6);
    txt(`원래 숫자 → ${f3(N.raw_1.final)} (오르락내리락)`,m.X(60),m.Y(17),{s:NW?11:13,w:800,col:C.plain});txt(`표준화 → ${f3(N.std_1.final)}`,m.X(110),m.Y(2.4),{s:NW?11:13,w:800,col:C.drop});return}
  /* 4~5: 표준화한 공간과 판정면 */const pr=cam({T});axesN(pr,AX3);
  dots(HARD.map(r=>({pr:pr(...posOf(r,1)),col:spamCol(r),r:NW?2.3:3,al:.85})));
  if(si===4){const w=NW?W-24:300,x=12,y=12;panel(x,y,w,50);txt("z = (값 − 평균) ÷ 표준편차",x+10,y+20,{s:NW?11:13,w:800,mono:1});
    txt(`글자 수: (값 − ${H3.mu[0].toFixed(0)}) ÷ ${H3.sd[0].toFixed(0)} · 링크: (값 − ${H3.mu[1].toFixed(2)}) ÷ ${H3.sd[1].toFixed(2)}`,x+10,y+38,{s:NW?8:10,mono:1,col:C.mute})}
  if(si>=5||(si===4&&f>.5)){sheet(pr,si===4?ease((f-.5)*2):1);if(si>=5)badge(`비용 ${f3(H3.norm.std_1.final)} · 시험 ${f3(H3.test)}`,W/2,H-16,{s:NW?12:14,col:C.sum})}}

/* ---------- 7 잘 배웠나? ---------- */
function s7(si,f,T){const NW=NARROW();const items=[["'전부 정상' 기준선",H2.base,C.off,0],["바닥 두 축 · 퍼셉트론",H2.perc_test,C.dash,0],["바닥 두 축 · 경사하강",H2.gd_test,C.drop,1],["세 축 · 원래 숫자",H3.norm.raw_1.test,C.dash,2],["세 축 · 표준화",H3.test,C.sum,2]];
  const x=14,y=14,w=W-28,h=H-28;panel(x,y,w,h);txt(`어려운 메일 · 처음 보는 ${H2.n_test}통으로 맞힌 비율`,x+12,y+22,{s:NW?11:13,w:800});
  const lw=NW?120:200,bw=w-lw-80,rh=Math.min(46,(h-50)/items.length);
  items.forEach(([n,v,col,st],i)=>{const show=si===0?i<1:si===1?i<3:true,k=si===2&&i>=3?ease(f*1.5-(i-3)*.3):1;if(!show)return;const yy=y+44+i*rh;
    txt(n,x+12,yy+rh*.55,{s:NW?10:12,w:700,col:i===4?C.sum:C.ink});const L=(v-.5)/.5*bw*k;rr(x+lw,yy+rh*.2,bw,rh*.5,5);c.fillStyle=C.grid;c.fill();rr(x+lw,yy+rh*.2,Math.max(6,L),rh*.5,5);c.fillStyle=col;c.fill();
    txt(f3(v),x+lw+bw+8,yy+rh*.6,{s:NW?11:13,mono:1,w:800,col:i===4?C.sum:C.ink,al:k})});
  txt("막대는 0.5부터 그림",x+w-12,y+h-10,{a:"right",s:10,col:C.mute});
  if(si>=3){const r=NW?18:26;face("f_jup_happy",x+w-r-14,y+r+12,r,C.Y);txt("화면 초록!",x+w-2*r-24,y+r+16,{a:"right",s:12,w:800,col:C.Y})}}

/* ---------- 8 연표 ---------- */
const HIST=[[1847,"경사하강","코시",C.drop],[1958,"퍼셉트론","로젠블랫",C.sum],[1969,"XOR 한계","민스키·페퍼트",C.plain],[1986,"역전파","러멜하트·힌턴·윌리엄스",C.vio],[2015,"배치 정규화","이오페·세게디",C.cyan]];
function s8(si,f,T){const NW=NARROW();const pr=cam({T,center:[7,3,1],yaw:.3,pit:.3,k:NW?16:12,cy:H*.6});
  line3(pr,[0,0,0],[14,0,0],C.X,2.4);const E=pr(14.3,0,0);txt("시간 →",E[0],E[1]+4,{s:12,w:800,col:C.X});
  HIST.forEach(([yr,n,who,col],i)=>{const vis=si===0?i<2:true,k=si===0?ease(f*2-i*.6):i>=2?ease(f*2-(i-2)*.5):1;if(!vis||k<=0)return;const x=1.4+i*2.8,h=(1.6+i*1.1)*k,b0=x-.35,b1=x+.35;
    poly(pr,[[b0,0,0],[b1,0,0],[b1,h,0],[b0,h,0]],col,C.ink,.8,1);poly(pr,[[b1,0,0],[b1,0,.7],[b1,h,.7],[b1,h,0]],col,C.ink,.55,1);poly(pr,[[b0,h,0],[b1,h,0],[b1,h,.7],[b0,h,.7]],col,C.ink,.95,1);
    const Y=pr(x,0,0);txt(String(yr),Y[0],Y[1]+16,{a:"center",s:NW?10:12,mono:1,w:800,col:C.X,al:k});
    const P=pr(x,h+.3,.35);badge(n,P[0],P[1]-26,{s:NW?10:12,col,al:k});if(!NW||i%2===0)txt(who,P[0],P[1]-6,{a:"center",s:NW?9:11,w:600,col:C.mute,al:k})});
  txt("연도 사이 간격은 같게 놓았어요 (순서만 지킴)",W/2,H-10,{a:"center",s:10,col:C.mute})}

/* ---------- 9 코드와 결과 ---------- */
function s9(si,f,T){const NW=NARROW();const N=H3.norm;const rows=[["장면","방법","처음 보는 메일"],
   ["쉬운 메일","퍼셉트론 · "+ES.n_fix+"번 고침",`${f3(ES.test)} (기준선 ${f3(ES.base)})`],
   ["어려운 메일","바닥 두 축 · 퍼셉트론",`${f3(H2.perc_test)} (기준선 ${f3(H2.base)})`],
   ["","바닥 두 축 · 경사하강",f3(H2.gd_test)],
   ["비용 그릇","보폭 0.5 / 0.05 · 60걸음",`${f3(BW.balls["0.5"].cost.at(-1))} / ${f3(BW.balls["0.05"].cost.at(-1))}`],
   ["세 번째 축","원래 숫자 · 보폭 1",`비용 ${f3(N.raw_1.final)} · ${f3(N.raw_1.test)}`],
   ["","표준화 · 보폭 1",`비용 ${f3(N.std_1.final)} · ${f3(H3.test)}`]];
  const x=14,w=W-28,rh=Math.min(44,(H-40)/rows.length),y0=(H-rh*rows.length)/2;panel(x,y0-8,w,rh*rows.length+12);
  rows.forEach((r,i)=>{const y=y0+rh*i+rh*.62,al=i===0?1:Math.min(1,(si===0?f*8:9)-i+1);if(al<=0)return;r.forEach((v,j)=>txt(v,x+(NW?8:12)+(NW?[0,w*.25,w*.6]:[0,w*.24,w*.6])[j],y,{s:NW?(j===2?10:9):13,w:i===0?700:j===2?800:600,mono:j===2&&i>0,col:i===0?C.mute:j===2?(i===6?C.sum:i===5?C.plain:C.ink):C.ink,al}));
    if(i>0){c.strokeStyle=C.grid;c.lineWidth=1;c.beginPath();c.moveTo(x+8,y0+rh*i);c.lineTo(x+w-8,y0+rh*i);c.stroke()}});
  txt(`가상 메일 ${ROWS.length}통 · 원작 「신경망은 틀리면서 배운다」 데이터 (seed 0)`,W/2,H-10,{a:"center",s:11,col:C.mute})}

/* ---------- 10 정리와 대가 ---------- */
function s10(si,f,T){const NW=NARROW();const pr=cam({T});axesN(pr,AX3);dots(ROWS.map(r=>({pr:pr(...posOf(r,1)),col:spamCol(r),r:NW?2:2.7,al:.8})));sheet(pr,.8);
  chips(KEY(),10);if(si>=1)badge("필요한 것: 틀려 볼 메일 · 쓸 축 고르기 · 눈금 맞추기",W/2,H-16,{s:NW?10:13,col:C.plain})}

const S=[s1,s2,s3,s4,s5,s6,s7,s8,s9,s10];
/* 3D가 그려지지 않는 환경을 위한 한 줄 글 */
const ALT=[`좌표 방에 메일 ${ROWS.length}통이 (x 링크, y 글자 수, z 느낌표) 점으로 찍혀 있습니다. 빨강 스팸, 파랑 정상. 결과: 쉬운 메일 ${f3(ES.test)}, 어려운 메일 ${f3(H2.gd_test)} → ${f3(H3.test)}.`,
 `쉬운 메일(업무 vs 광고 스팸)을 바닥 평면에 놓고, 판정선을 세운 벽이 틀린 메일마다 조금씩 돌아갑니다. ${ES.n_fix}번 고친 뒤 시험 ${f3(ES.test)} (기준선 ${f3(ES.base)}).`,
 `어려운 메일(뉴스레터 vs 피싱)은 바닥 평면에서 뒤엉켜 선 하나로 갈라지지 않습니다. 100바퀴째에도 ${H2.perc_err[99]}통을 틀리고 시험 ${f3(H2.perc_test)}.`,
 "시그모이드는 점수를 0~1 확률로 접고, ReLU는 0에서 한 번 꺾입니다. 꺾임 없는 두 층은 XOR 네 경우 중 셋만, ReLU 두 개는 넷 모두 맞힙니다.",
 `무게 w1·w2를 바닥에, 비용을 높이로 둔 그릇. 공이 비용 ${f3(BW.balls["0.5"].cost[0])}에서 굴러 보폭 0.5는 ${f3(BW.balls["0.5"].cost.at(-1))}, 보폭 0.05는 ${f3(BW.balls["0.05"].cost.at(-1))}까지 내려갑니다.`,
 `어려운 메일을 글자 수 높이로 들어 올리면 갈라집니다. 원래 숫자로 학습하면 비용 ${f3(H3.norm.raw_1.final)}, 표준화하면 ${f3(H3.norm.std_1.final)}이고 시험 ${f3(H3.test)}.`,
 `처음 보는 어려운 메일 ${H2.n_test}통으로 맞힌 비율: 기준선 ${f3(H2.base)}, 두 축 ${f3(H2.gd_test)}, 세 축 원래 숫자 ${f3(H3.norm.raw_1.test)}, 세 축 표준화 ${f3(H3.test)}.`,
 "연표: 1847 코시 경사하강 · 1958 로젠블랫 퍼셉트론 · 1969 민스키·페퍼트 XOR 한계 · 1986 러멜하트·힌턴·윌리엄스 역전파 · 2015 이오페·세게디 배치 정규화.",
 "결과 표: 장면별 방법과 처음 보는 메일 결과, 코드 패널의 해당 줄이 켜집니다.",
 "좌표 방으로 돌아와 판정면과 핵심 숫자 세 개를 다시 봅니다."];
