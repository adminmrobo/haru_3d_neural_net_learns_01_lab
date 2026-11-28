/* ---------- 마지막 대사가 끝나면: 클리어 이벤트 ----------
   픽셀 색종이 + 결과 카드 여섯 장이 한 장씩 뒤집히고, 이번 회차 연출로 하루 · 주판봇 · 초파리가 차례로 튀어 오르고, 칭찬받은 주판봇 화면이 초록으로 빛난다.
   카드 숫자는 실험 기록(D)에서 가져온다(빌드 때 END에 넣음). */
const ENDCARDS=END.cards;
const CONF=(()=>{let a=7;const r=()=>(a=(a*16807)%2147483647)/2147483647;return Array.from({length:90},()=>({x:r(),d:r(),s:4+r()*5,v:.18+r()*.25,w:r()*6.28,k:Math.floor(r()*5)}))})();
const XF=["f_haru","f_jup_happy","f_fly"].map(k=>{const im=new Image();im.src=HARU[k];return im});
function endScene(t){const NW=W<560,pal=[C.sum,C.plain,C.drop,C.vio,C.cyan];c.fillStyle=C.bg;c.fillRect(0,0,W,H);
  CONF.forEach(p=>{const y=((p.d+t*p.v*(REDUCE?0:1))%1.1-.05)*H,x=p.x*W+Math.sin(t*1.3+p.w)*14;c.fillStyle=pal[p.k];c.globalAlpha=.75;c.fillRect(Math.round(x),Math.round(y),p.s,p.s)});c.globalAlpha=1;
  const pop=ease(Math.min(1,t*1.6)),ts=(NW?24:38)*(.6+.4*pop);txt(END.title,W/2,NW?34:50,{a:"center",s:ts,w:900,col:C.sum,al:pop,mono:1});
  txt(END.sub,W/2,NW?56:80,{a:"center",s:NW?11:13,w:700,col:C.ink,al:ease(t*1.2-.4)});
  const cols=3,rows=Math.ceil(ENDCARDS.length/cols),gap=NW?6:10,top=NW?70:100,bottom=NW?62:78,cw=Math.min(NW?(W-28-2*gap)/3:210,(W-28-2*gap)/3),ch=Math.min((H-top-bottom-(rows-1)*gap)/rows,100),x0=(W-(cols*cw+(cols-1)*gap))/2;
  ENDCARDS.forEach((cd,i)=>{const x=x0+(i%cols)*(cw+gap),y=top+Math.floor(i/cols)*(ch+gap),k=Math.max(0,Math.min(1,(t-.6-i*.25)*3)),sx=Math.abs(Math.cos((1-k)*Math.PI/2));if(k<=0)return;
    c.save();c.translate(x+cw/2,y+ch/2);c.scale(Math.max(.02,k<1?sx:1),1);c.translate(-cw/2,-ch/2);
    const col=C[cd.col]||C.ink;c.fillStyle=C.panel;c.fillRect(0,0,cw,ch);c.strokeStyle=col;c.lineWidth=2;c.strokeRect(0,0,cw,ch);c.fillStyle=col;c.fillRect(0,0,cw,NW?4:6);
    txt(cd.name,8,NW?18:26,{s:NW?10:13,w:800,col});txt(cd.val,8,ch*.66,{s:NW?(cd.val.length>8?11:14):(cd.val.length>9?17:22),mono:1,w:800,col:C.ink});txt(cd.note,8,ch-(NW?6:10),{s:NW?8:10,col:C.mute});
    c.restore();
    if(k>=1&&t-.6-i*.25<.6){c.globalAlpha=Math.max(0,1-(t-.6-i*.25-.33)/.27);c.strokeStyle=C.sum;c.lineWidth=3;c.strokeRect(x-3,y-3,cw+6,ch+6);c.globalAlpha=1}});
  /* 하루 · 주판봇 · 초파리가 차례로 튀어 올라 인사 (주판봇은 초록 빛) */const t0=.6+ENDCARDS.length*.25+.2,r=NW?16:22;
  XF.forEach((im,i)=>{const tt=t-t0-i*.25;if(tt<0)return;const jump=REDUCE?0:Math.max(0,Math.sin(Math.min(Math.PI,tt*5)))*(NW?10:16)+(tt>.7?Math.abs(Math.sin((t+i)*3))*(NW?2:4):0),
      x=W/2+(i-1)*(r*2.8),y=H-(NW?40:54)-jump,col=["#957cc9",C.Y,"#b8334a"][i];if(i===1&&tt>.3){c.globalAlpha=.35+.25*Math.sin(t*6);c.fillStyle=C.Y;c.beginPath();c.arc(x,y,r+8,0,7);c.fill();c.globalAlpha=1}c.save();c.beginPath();c.arc(x,y,r,0,7);c.fillStyle="#fff";c.fill();c.clip();if(im.complete&&im.naturalWidth)c.drawImage(im,x-r,y-r,2*r,2*r);c.restore();c.strokeStyle=col;c.lineWidth=2.5;c.beginPath();c.arc(x,y,r,0,7);c.stroke();
    txt(["하루","주판봇","초파리"][i],x,y-r-5,{a:"center",s:NW?10:12,w:800,col})});
  if(t>t0+1)badge("주판봇, 화면이 초록이에요!",W/2,H-(NW?6:10),{s:NW?11:13,col:C.sum,al:ease((t-t0-1)*2)})}
