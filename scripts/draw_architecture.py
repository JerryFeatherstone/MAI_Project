"""Render the report's layer diagram without using any patient imagery."""
from pathlib import Path
import matplotlib as mpl
from matplotlib import font_manager as fm
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

W, H = 1800, 1080
INK, BODY, MUTED = "#123145", "#25475A", "#506B7B"
G, T, L = "#007E72", "#B7511E", "#3168A6"
LINE = "#496474"
names = {f.name for f in fm.fontManager.ttflist}
FONT = next((x for x in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                         "PingFang SC", "SimHei") if x in names), None)
if not FONT:
    raise RuntimeError("请安装支持中文的字体，例如 Noto Sans CJK SC")
mpl.rcParams.update({"svg.fonttype": "path", "svg.hashsalt": "global-film",
                     "mathtext.fontset": "dejavusans", "font.family": FONT})
fig = plt.figure(figsize=(18, 10.8), facecolor="#FCFDFD")
ax = fig.add_axes([0, 0, 1, 1], xlim=(0,W), ylim=(H,0))
ax.axis("off")


def rect(x,y,w,h,fill,stroke="none",r=13,lw=1):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",
                                lw=lw,facecolor=fill,edgecolor=stroke))


def text(x,y,s,size=20,c=INK,b=False,align="center",latin=False):
    ax.text(x,y,s,ha=align,va="center",fontsize=size*.72,color=c,
            fontweight="bold" if b else "normal",
            fontfamily="DejaVu Sans" if latin else FONT)


def line(p,q,c=LINE,lw=1.75):
    ax.plot([p[0],q[0]],[p[1],q[1]],color=c,lw=lw,solid_capstyle="round",zorder=2)


def arrow(p,q,c=LINE,lw=1.8):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle="-|>",mutation_scale=13,
                                shrinkA=0,shrinkB=0,color=c,lw=lw,zorder=3))


def node(x,y,w,top,mid,bottom,color,stroke):
    rect(x,y-66,w,132,"white",stroke,12,1.1)
    text(x+w/2,y-36,top,21,color,True)
    text(x+w/2,y+2,mid,18,BODY)
    text(x+w/2,y+37,bottom,17,INK,True,latin=True)


def volume(x,y,c,fill,layers):
    for d in reversed(range(layers)):
        a,b=x+d*5,y-d*4
        ax.add_patch(Polygon([(a,b),(a+58,b),(a+58,b+53),(a,b+53)],closed=True,
                             edgecolor=c,facecolor=fill,lw=1.2))
    for i in range(1,4):
        line((x+i*14.5,y),(x+i*14.5,y+53),c,.52)
        line((x,y+i*13.25),(x+58,y+i*13.25),c,.52)


rect(43,36,9,81,G,r=4)
text(75,58,"B + Global FiLM",38,INK,True,"left",True)
text(430,58,"双视野三维分类网络",32,INK,True,"left")
text(76,104,"输入为同一次检查的 NCCT、已有 ROI 及 22 项手工特征。张量尺寸按通道 × 深度 × 高 × 宽标注。",19,MUTED,False,"left")
for x,v,t,c in [(1380,"22,521","全部参数",INK),(1600,"+528","FiLM 参数",T)]:
    text(x,54,v,33,c,True,latin=True)
    text(x,99,t,19,BODY,True)
line((1490,36),(1490,116),"#D3E1E4",1.1)

# Global and lesion paths.
for y,tag,desc,d,c,tint,border in [
        (250,"G","全局视野",24,G,"#E4F5F1","#96CEC4"),
        (736,"L","病灶视野",16,L,"#E9F2FB","#A7C6E4")]:
    rect(42,y-106,1276,212,tint,r=19)
    text(66,y-67,f"{tag}    {desc}",24,c,True,"left")
    volume(72,y-12,c,tint,7 if d==24 else 4)
    text(181,y+5,"CT",19,c,True,latin=True)
    text(181,y+32,"+ ROI",17,c,True,latin=True)
    text(141,y+76,f"2 × {d} × 256²",17,INK,True,latin=True)
    arrow((221,y),(259,y),c)
    node(262,y,184,"4 × 4 分块投影","GN  +  SiLU",f"8 × {d} × 64²",c,border)
    arrow((447,y),(481,y),c)
    node(484,y,187,"3D 卷积 1","步幅 2  +  GN",f"12 × {d//2} × 32²",c,border)
    arrow((672,y),(705,y),c)
    if d==24:
        rect(708,y-66,140,132,"#FFF5E9","#DD8851",12,1.4)
        text(778,y-35,"FiLM",23,T,True,latin=True)
        text(778,y+2,"逐通道调制",18,T,True)
        text(778,y+37,"→ SiLU",18,INK,True,latin=True)
    else:
        rect(708,y-66,140,132,"white",border,12,1.1)
        text(778,y-17,"SiLU",22,c,True,latin=True)
        text(778,y+20,"无调制",18,BODY)
    arrow((849,y),(882,y),c)
    node(885,y,188,"3D 卷积 2","GN  +  SiLU",f"16 × {d//4} × 16²",c,border)
    arrow((1074,y),(1107,y),c)
    node(1110,y,185,"残差与池化","均值  +  ROI","16 + 16 = 32",c,border)
    arrow((1296,y),(1328,y),c)

# The conditioning branch crosses neither image stream.
rect(42,373,1276,239,"#FFF1E5",r=19)
text(66,416,"T    手工特征",24,T,True,"left")
for i,v in enumerate([27,54,31,65,44,51,22,61,42,18,35]):
    rect(70+13*i,525-v,8,v,T if i%2==0 else "#E19C6F",r=3)
text(141,564,"22 维向量",19,INK,True)
arrow((221,493),(259,493),T)
node(262,493,184,"标准化","按拟合集计算","22 → 22",T,"#ECB589")
line((447,493),(480,493),T)
line((480,440),(480,552),T)
ax.scatter([480],[493],s=30,c=T,zorder=4)
for y,h1,h2 in [(440,"条件映射  ·  无偏置","22 → 24"),(552,"末端嵌入  ·  Linear + SiLU","22 → 32")]:
    arrow((480,y),(516,y),T)
    rect(519,y-41,330,82,"white","#ECB589",12,1.05)
    text(684,y-16,h1,19,T,True)
    text(684,y+16,h2,18,INK,True,latin=True)
arrow((778,398),(778,318),T,2.3)
text(795,362,"12 个缩放量 + 12 个偏移量",17,T,True,"left")
text(901,427,"仅在全局第一层归一化后调制",20,T,True,"left")
text(901,463,"同一通道共享系数，初始变换为恒等映射。",17,BODY,False,"left")
arrow((850,552),(1328,552),T)
text(1090,529,"保留末端 32 维手工特征",18,T,True)

# Residual fusion and a training-only threshold.
line((1330,250),(1330,736),INK)
line((1330,267),(1350,267),INK)
arrow((1350,267),(1375,267),"#BDECE3")
rect(1350,144,407,698,INK,r=19)
text(1554,186,"三路融合与分类",25,"white",True)
rect(1376,219,355,107,"#23475B",r=12)
text(1554,250,"拼接  G、L、T",21,"white",True)
text(1554,291,"32 + 32 + 32 → 96",20,"#BDECE3",True,latin=True)
arrow((1554,328),(1554,358),"#A9DAD4")
rect(1376,361,355,130,"#23475B",r=12)
text(1554,390,"残差通道门控",21,"white",True)
text(1554,427,"96 → 16 → 96",19,"#BDECE3",True,latin=True)
text(1554,463,"每个通道独立赋权",18,"#E2EFF4")
arrow((1554,493),(1554,523),"#A9DAD4")
rect(1376,526,355,105,"#23475B",r=12)
text(1554,557,"Dropout 0.35  +  Linear",20,"white",True,latin=True)
text(1554,598,"96 → 1   /   Sigmoid",19,"#BDECE3",True,latin=True)
arrow((1554,633),(1554,663),"#A9DAD4")
rect(1376,666,355,143,"#D5F4EA",r=12)
text(1554,695,"CVST 分数",23,INK,True)
text(1554,737,"分数 ≥ 训练集折外阈值",19,INK)
text(1554,778,"是  →  CVST      否  →  PICH",19,G,True)

# Complementary detail panels.
for x,w,title,color in [(42,595,"01    全局 FiLM",T),(655,516,"02    两路影像独立编码",L),(1189,568,"03    残差门控 B",G)]:
    rect(x,866,w,174,"white","#CFDDE3",14,1)
    text(x+25,903,title,21,color,True,"left")
text(67,957,r"$[\Delta\gamma,\beta]=0.5\,\tanh(Wt)$",23,INK,False,"left")
text(67,1003,r"$F^\prime=(1+\Delta\gamma)\odot F+\beta$",23,INK,False,"left")
text(403,957,"W 为 24 × 22",18,BODY,True,"left")
text(403,1003,"零初始化，无偏置",17,BODY,False,"left")
text(680,956,"两次 3 × 3 × 3 卷积，步幅均为 2。",18,BODY,False,"left")
text(680,1001,"通道门控残差后接均值和 ROI 加权池化。",18,BODY,False,"left")
text(1214,955,r"$z^\prime=z\odot[0.5+\sigma(a(z))]$",23,INK,False,"left")
text(1214,1002,"各通道的增益在 0.5 与 1.5 之间。",18,BODY,False,"left")

if __name__ == "__main__":
    out = Path("results/final")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out/"Global_FiLM.png",dpi=200)
    fig.savefig(out/"Global_FiLM.svg",metadata={"Date":None,"Creator":"MAI Project"})
    svg = out/"Global_FiLM.svg"
    lines = svg.read_text(encoding="utf8").splitlines()
    svg.write_text("".join(line.rstrip()+"\n" for line in lines), encoding="utf8", newline="\n")
    fig.savefig(out/"Global_FiLM.pdf",metadata={"Creator":"MAI Project","CreationDate":None})
    plt.close(fig)
