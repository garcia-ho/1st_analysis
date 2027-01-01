"""Run python reports_2026.py [all|hs|hku] from the project environment.
Produces A4 reports directly from raw exports. No notebook state is required.
The interpretations are written for the December 2026 exports. Review the prose
and chart limits before publishing reports based on a different intake.
"""
import argparse
from io import BytesIO
import os
import tempfile
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "ai-literacy-mpl"))
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import matplotlib
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor, Color
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
from study.analysis import (
    ROOT, COHORTS, CONTROLS, AI, MED, KEEP, FACT, SES, PRIOR, OUT, EXP, TOPICS,
    schools, university, adjusted, network, interval, change, contrast, model,
    pathways, split, check, f, hs, stats,
)

DEST = ROOT / "output"
W, H = A4
NAVY, INK, GRAY, LIGHT = "#102846", "#233D58", "#526780", "#EDF3F8"
TEAL, BLUE, ORANGE, PINK = "#037769", "#2756C1", "#BE500F", "#AD3868"
COLORS = [BLUE, ORANGE, TEAL]
for font, suffix in [("Book", ""), ("Bold", "-Bold")]:
    path = ROOT / matplotlib.get_data_path() / "fonts/ttf" / ("DejaVuSans"+suffix+".ttf")
    pdfmetrics.registerFont(TTFont(font, str(path)))


def fmt(x):
    return "<.001" if x < .001 else f"{x:.3f}"


def ci(lo, hi):
    return f"{lo:+.2f} to {hi:+.2f}"


def direction(x):
    return "higher" if x >= 0 else "lower"


class Report:
    """Page layout in points, with y measured from the top of an A4 sheet."""
    def __init__(self, filename, label, pages, accent=TEAL):
        DEST.mkdir(parents=True, exist_ok=True)
        self.path = DEST / filename
        self.buffer = BytesIO()
        self.c = Canvas(self.buffer, pagesize=A4, invariant=1)
        self.c.setTitle(label + " | AI literacy and socioeconomic background")
        self.label, self.pages, self.accent, self.index = label, pages, accent, 0

    def text(self, x, y, s, size=10, color=INK, bold=False, align="left", width=None):
        font = "Bold" if bold else "Book"
        s = str(s)
        length = pdfmetrics.stringWidth(s, font, size)
        if width and length > width + .1:
            raise ValueError(f"Page {self.index}, width {length:.1f} > {width}: {s}")
        x -= length * dict(left=0, center=.5, right=1)[align]
        check(x >= 0 and x+length <= W and y < H, "Outside page: "+s)
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font, size)
        self.c.drawString(x, H-y, s)

    def line(self, x, y, u, v, color="#D3E0EA", width=1):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(width)
        self.c.line(x, H-y, u, H-v)

    def rect(self, x, y, w, h, color, radius=0):
        self.c.setFillColor(HexColor(color) if isinstance(color, str) else color)
        self.c.roundRect(x, H-y-h, w, h, radius, fill=1, stroke=0)

    def dot(self, x, y, color, r=4):
        self.c.setFillColor(HexColor(color))
        self.c.circle(x, H-y, r, fill=1, stroke=0)

    def para(self, y, s, x=42, width=511, size=11, maxlines=4):
        lines = simpleSplit(s, "Book", size, width)
        check(len(lines) <= maxlines, f"Check wrapping, page {self.index}: {lines}")
        for i, line in enumerate(lines):
            self.text(x, y+i*size*1.5, line, size)
        return y+len(lines)*size*1.5

    def page(self, section, title, intro):
        if self.index:
            self.c.showPage()
        self.index += 1
        self.rect(0, 0, W, 7, self.accent)
        self.text(42, 38, self.label.upper(), 9, self.accent, True)
        self.text(553, 38, section.upper(), 9, GRAY, True, "right")
        self.line(42, 51, 553, 51)
        self.text(41, 88, title, 22, NAVY, True, width=515)
        self.para(115, intro, maxlines=3)
        self.line(42, 789, 553, 789)
        self.text(42, 810, "AI LITERACY     /     QUESTIONNAIRE STUDY", 8.5, GRAY, True)
        self.text(553, 810, f"{self.index:02d}    /    {self.pages:02d}", 9, self.accent, True, "right")

    def heading(self, y, title):
        self.text(42, y, title, 13, NAVY, True, width=512)

    def note(self, title, body, y=660):
        self.rect(42, y, 511, 772-y, "#E6F5EF" if self.accent == TEAL else LIGHT, 6)
        self.rect(42, y+7, 3, 765-y, self.accent)
        self.text(57, y+23, title, 11.5, self.accent, True, width=480)
        self.para(y+44, body, 57, 480, 10.4, int((772-y-39)/15.6))

    def metrics(self, y, entries):
        for i,(number, label) in enumerate(entries):
            x = 42 + i*174
            self.rect(x, y, 163, 79, NAVY if i==0 else LIGHT, 5)
            self.text(x+12, y+36, number, 22, "#FFFFFF" if not i else self.accent, True)
            self.text(x+12, y+60, label, 9.3, "#FFFFFF" if not i else INK, True, width=142)

    def table(self, y, headers, rows, widths, step=27, size=9.5):
        check(sum(widths)==511, "table widths")
        for i, row in enumerate([headers]+list(rows)):
            top = y+i*step
            self.rect(42, top, 511, step, NAVY if i==0 else (LIGHT if i%2 else "#FAFBFD"))
            x = 42
            for j,(s,w) in enumerate(zip(row,widths)):
                self.text(x+7 if j==0 else x+w-7, top+step/2+size*.34, s, size,
                          "#FFFFFF" if i==0 else INK, i==0 or j==0,
                          "left" if j==0 else "right", w-13)
                x += w

    def legend(self, y, labels, colors=COLORS):
        x = 44
        for label,color in zip(labels,colors):
            self.dot(x+3,y-3,color)
            self.text(x+13,y,label,9.5,GRAY,True)
            x += 32 + pdfmetrics.stringWidth(label,"Bold",9.5)
        check(x < 580, "Long legend")

    def bars(self, y, labels, values, step=55, top=5, colors=COLORS, left=190, decimals=2):
        a = np.asarray(values)
        if a.ndim == 1:
            a = a[:, None]
        check(a.shape == (len(labels), len(colors)), "Check row and series labels")
        for i,(label,row) in enumerate(zip(labels,a)):
            mid = y+step*i
            self.text(42, mid+3, label, 10, INK, True, width=left-48)
            gap = min(step/(len(row)+.45), 18)
            for j,v in enumerate(row):
                yy = mid+gap*(j-(len(row)-1)/2)
                self.rect(left, yy-gap*.34, 313, gap*.68, LIGHT, 2)
                self.rect(left, yy-gap*.34, 313*v/top, gap*.68, colors[j], 2)
                self.text(551, yy+3, f"{v:.{decimals}f}", 9.4, colors[j], True, "right")

    def forest(self, y, labels, rows, step=36, digits=2):
        extent = max(abs(v) for row in rows for v in row[:3]) * 1.06
        self.line(288, y-15, 288, y+step*(len(rows)-1)+14, GRAY)
        self.text(288,y-22,"0",9,GRAY,True,"center")
        self.text(553,y-22,"Estimate   [95% CI]",9,GRAY,True,"right")
        for i,(label,row) in enumerate(zip(labels,rows)):
            yy = y+step*i
            v,lo,hi = row[:3]
            self.text(42, yy+3, label, 9.5, INK, True, width=148)
            col = TEAL if v >= 0 else PINK
            point = lambda a: 288+94*a/extent
            self.line(point(lo),yy,point(hi),yy,col,1.8)
            for t in [lo,hi]:
                self.line(point(t),yy-4,point(t),yy+4,col,1.2)
            self.dot(point(v),yy,col,4.2)
            s = f"{v:+.{digits}f}  [{lo:.{digits}f}, {hi:.{digits}f}]"
            self.text(553, yy+3, s, 9.3, col, True, "right", 165)

    def save(self):
        check(self.index==self.pages,"Unexpected page count")
        self.c.save()
        pdf = self.buffer.getvalue()
        # Preview appends highlights after the original PDF. Keep annotated originals.
        existing = self.path.read_bytes() if self.path.exists() else b""
        if existing.startswith(pdf):
            print(self.path, self.pages, "pages (unchanged)")
            return self.path
        if b"/Annots" in existing:
            self.path = self.path.with_name(self.path.stem + "_regenerated.pdf")
            if self.path.exists() and b"/Annots" in self.path.read_bytes():
                raise FileExistsError(f"Both copies are annotated: {self.path}")
        self.path.write_bytes(pdf)
        print(self.path, self.pages, "pages")
        return self.path

def hs_report(label, result):
    d, g, tests, ranks, prior = result
    n, m = len(d), len(g)
    combined = label == "Combined"
    file = "Phase_1_HS_Report.pdf" if combined else f"Phase_1_HS_{label}.pdf"
    p = Report(file, ("High school   /   Pooled" if combined else label)+"   /   Phase I", 8)
    topics = list(hs.AI_IDEA_PAIRS)
    scores, names = list(hs.OUTCOME_LABELS), list(hs.OUTCOME_LABELS.values())
    dims = list(hs.SES_FACTOR_LABELS.values())
    count = int(d[PRIOR].sum())
    blocks = "A   AI literacy   /   B   Learning experiences"
    family = "C   Family background   /   A + B   Outcomes"
    u, c = d[FACT].mean()
    p.page(blocks, "AI literacy and learning experiences",
           "This Phase I survey examines how AI literacy varies with family background. Five learning experiences are potential mediators: they might help explain why students with different backgrounds report different levels of AI literacy.")
    p.metrics(174, [(str(n),"Students surveyed"),(str(m),"Family profiles"),(str(count),"Prior AI learning")])
    p.heading(294,"Mean scores on the five-point response scale")
    p.bars(329,names,d[scores].mean(),step=37,colors=[TEAL])
    p.para(594,"The first two scores describe AI literacy. The remaining five describe learning experiences. Higher language difficulty indicates a greater barrier. Students also reported whether they had taken part in an AI course, workshop or school activity.",size=10.3)
    p.note("AI literacy scores",
           f"Mean confidence was {c:.2f}/5 and mean understanding was {u:.2f}/5, a difference of {c-u:.2f} points. Students reported greater confidence in responding to AI problems than in recognising AI limitations. Self-reported confidence does not establish practical proficiency.")

    p.page("Blocks A, B and C   /   Scoring", "Questionnaire structure and scoring",
           "The diagram shows a proposed relationship. Family circumstances may influence learning experiences, which may in turn relate to AI literacy. A single survey cannot establish that sequence.")
    for i,(title,role,color) in enumerate([
            ("C   Family background","SES measures",TEAL),
            ("B   Learning experiences","Possible mediators",PINK),
            ("A   AI literacy","Outcomes",BLUE)]):
        x = 42 + 180*i
        p.rect(x,177,151,61,LIGHT,5)
        p.text(x+75.5,201,title,9.5,color,True,"center",148)
        p.text(x+75.5,220,role,9.5,INK,False,"center")
        if i < 2:
            p.line(x+154,207,x+176,207,GRAY)
            for dy in [-4,4]:
                p.line(x+171,207+dy,x+176,207,GRAY)
    p.heading(274,"Block A. Five big ideas in AI literacy")
    for i,topic in enumerate(topics):
        p.text(43+257*(i%2),303+22*(i//2),f"{i+1}.  {topic}",10.4,BLUE,True)
    p.para(374,"Each idea has two questions. We reverse the five misleading statements and average their scores for understanding. We average the five self-ratings separately for confidence. Both scores range from 1 to 5.",size=10.5)
    p.heading(443,"Block B. Five potential mediators")
    p.para(468,"Each score averages two responses. Conceptual exposure measures familiarity with AI concepts. Learning support covers help from others. Practical AI use includes trying prompts. Language difficulty concerns English materials. Checking information covers judging reliability.",size=10.5)
    p.heading(557,"Block C. Two measures of socioeconomic status (SES)")
    p.para(581,"Parental education averages the two parents' education levels. The household resources score gives equal weight to income, housing type, financial security and space per person, estimated from home and household size categories. We put these four measures on a common scale before averaging them.",size=10.3)
    reason = ("One parent education response was marked inapplicable." if n!=m else
              "Every student supplied all six family measures.")
    p.note("Sample used for comparisons",
           f"All {n} students contributed to the AI literacy and learning experience summaries. {reason} The SES analyses therefore include {m} students. We compare the five possible mediators across groups without estimating causal effects.")

    p.page("Block A   /   AI literacy", "AI literacy by topic",
           "Each bar shows the mean for one question on a scale from 1 to 5. A score of 3 is the midpoint. The two questions address different aspects of the same topic: recognising an AI limitation and reporting confidence in responding to it.")
    values = d[AI].mean().values.reshape(2,5).T
    alpha = hs.ai_idea_consistency(d)["Cronbach alpha"].values
    p.legend(184,OUT)
    p.text(550,184,"Pair alpha",9,GRAY,True,"right")
    for i,(topic,row) in enumerate(zip(topics,values)):
        y = 230+59*i
        p.text(42,y+3,topic,10,INK,True,width=186)
        for j,v in enumerate(row):
            yy=y+19*j-10
            p.rect(232,yy-6,193,12,LIGHT,2)
            p.rect(232,yy-6,193*v/5,12,COLORS[j],2)
            p.text(467,yy+3,f"{v:.2f}",10,COLORS[j],True,"right")
        p.text(550,y+3,f"{alpha[i]:.2f}",10,INK,True,"right")
    p.heading(526,"Consistency within each pair of questions")
    p.para(552,"Cronbach's alpha describes how closely students' answers to the two questions vary together. A negative value means that higher scores on one question tended to accompany lower scores on the other. With only two questions and a small sample, alpha is imprecise.",size=10.5)
    p.para(624,"We report understanding and confidence separately because students may feel confident acting on a problem without recognising its cause.",size=10.1)
    low = values[:,0].argmin()
    p.note("Interpretation of topic scores",
           f"Understanding was lowest for “{topics[low]}” ({values[low,0]:.2f}/5). Confidence on the paired question averaged {values[low,1]:.2f}/5. Students appeared less certain about why an AI decision can be difficult to explain than about their ability to respond to this problem.")

    p.page(blocks, "Distribution of questionnaire scores",
           "Each dot represents one student. Stacked dots indicate identical scores. The vertical line marks the median, or middle score. The first two rows show AI literacy and the remaining five show the proposed mediators.")
    for i,key in enumerate(scores):
        y = 218+i*66
        p.text(42,y-18,names[i],10,INK,True)
        p.text(42,y-1,f"Mean {d[key].mean():.2f}   Median {d[key].median():.2f}",9,GRAY)
        xx = lambda v: 209+81*(v-1)
        p.line(209,y,533,y)
        p.line(xx(d[key].median()),y+2,xx(d[key].median()),y-45,NAVY,1.6)
        for j in range(1,6):
            p.text(xx(j),y+13,j,8,GRAY,False,"center")
        for v,k in d[key].round(3).value_counts().items():
            for h in range(k):
                p.dot(xx(v),y-6-h*min(8,36/max(1,k-1)),BLUE if i<2 else TEAL,3.2)
    lang = d["language_load_score"]
    p.note("Language difficulty",
           f"Language difficulty averaged {lang.mean():.2f}/5 (range {lang.min():.1f} to {lang.max():.1f}). Of {n} students, {int((lang>3).sum())} scored above the midpoint of 3. Higher scores indicate that students relied more on translation or needed more time to understand English-language AI materials.")

    for i,dim in enumerate(dims):
        sub = tests.loc[tests.ses_factor==SES[i]]
        a,b = int(sub.n_lower.iloc[0]),int(sub.n_higher.iloc[0])
        p.page(family, "Outcomes by "+dim.lower(),
               f"The lower {dim.lower()} group includes {a} students at or below the median. The higher {dim.lower()} group includes {b} students above it. We compare average scores on the same 1 to 5 scale.")
        short = ["education","resources"][i]
        p.table(175,["Mean score","Lower "+short,"Higher "+short,"Gap","BH p"],
                [[x.Outcome,f"{x.mean_lower:.2f}",f"{x.mean_higher:.2f}",f"{x.difference:+.2f}",fmt(x.p_bh)]
                 for x in sub.itertuples()], [149,105,112,68,77],step=25,size=9.1)
        p.para(398,"Welch's two-sided t-test compares means while allowing the groups to differ in variability. The table shows only Benjamini-Hochberg (BH) adjusted p-values. This correction limits false discoveries across the seven tests on this page.",size=10.3)
        p.heading(464,"Mean differences and 95% confidence intervals")
        p.para(486,"The gap is the higher group's mean minus the lower group's mean. Intervals are unadjusted.",size=10)
        p.forest(525,names,sub[["difference","difference_ci_low","difference_ci_high"]].values,step=20)
        row = sub.loc[sub.difference.abs().idxmax()]
        p.note("Interpretation of group differences",
               f"The largest absolute difference was in {row.Outcome if row.Outcome.startswith('AI ') else row.Outcome.lower()} (gap {row.difference:+.2f} points, adjusted p = {fmt(row.p_bh)}). The higher {dim.lower()} group scored {abs(row.difference):.2f} points {direction(row.difference)}. None of the seven tests reached the adjusted 0.05 threshold. Small groups leave these differences uncertain.")

    p.page(family,"Associations across the SES range",
           "Spearman's rank correlation examines whether two scores tend to rise together across all complete profiles. It uses the full ordering of scores without separating students into lower and higher groups.")
    p.heading(189,"Rank correlations with the seven outcomes")
    p.legend(222,dims,[BLUE,ORANGE])
    for j,name in enumerate(names):
        y = 262+39*j
        p.text(42,y+4,name,10,INK,True)
        p.line(202,y,473,y)
        p.line(337.5,y-19,337.5,y+19,GRAY)
        for k in range(2):
            v = ranks.rho.iloc[k*7+j]
            yy = y+(-7 if k==0 else 7)
            p.line(337.5,yy,337.5+135*v,yy,COLORS[k],2)
            p.dot(337.5+135*v,yy,COLORS[k])
            p.text(550,yy+3,f"{v:+.2f}",9.5,COLORS[k],True,"right")
    for x,s in [(202,"-1"),(337.5,"0"),(473,"+1")]:
        p.text(x,532,s,9,GRAY,False,"center")
    best = ranks.loc[ranks.rho.abs().idxmax()]
    p.para(569,"A positive correlation means higher SES scores tend to accompany higher outcome scores. A negative correlation indicates the opposite pattern. We applied the BH correction to the seven approximate p-values for each SES measure separately. With small samples, individual responses can substantially change the rankings.",size=10.5)
    p.note("Interpretation of rank correlations",
           f"The strongest association was between {dims[SES.index(best.ses_factor)].lower()} and {best.Outcome.lower()} (Spearman's rho = {best.rho:+.2f}, adjusted p = {fmt(best.p_bh)}). Students with higher {dims[SES.index(best.ses_factor)].lower()} tended to report {direction(best.rho)} scores on this measure. The association was not statistically significant.")

    p.page("Blocks C and A   /   Prior AI learning","Prior AI learning and main findings",
           f"Of {n} students, {count} reported a previous AI course, workshop or school activity. The table compares participation among the {m} students with complete family data. Each fraction shows participants divided by group size.")
    pc = adjusted(prior.p_value)
    p.table(179,["Family measure","Lower","Higher","BH p"],
            [[dims[i],f"{x.lower_prior_course}/{x.lower_total}",f"{x.higher_prior_course}/{x.higher_total}",
              fmt(pc[i])] for i,x in prior.iterrows()], [200,102,102,107],step=30)
    p.para(296,"Fisher's exact test examines whether participation is associated with group membership. It works with small counts. We report two-sided p-values after BH correction for both comparisons.",size=10.6)
    p.heading(376,"Summary of findings")
    gap = tests.query("ses_factor == 'ses_resources' and outcome == 'language_load_score'").iloc[0]
    for i,(title,body) in enumerate([
        ("AI literacy",f"Mean confidence ({c:.2f}/5) exceeded mean understanding ({u:.2f}/5). Understanding was lowest for “{topics[low]}” ({values[low,0]:.2f}/5). The two scores capture different aspects of AI literacy."),
        ("Learning experiences",f"The higher-resource group reported {abs(gap.difference):.2f} points {direction(gap.difference)} language difficulty (adjusted p = {fmt(gap.p_bh)}). This difference could reflect sampling variation."),
        ("Socioeconomic background",f"None of the 14 group comparisons reached the adjusted 0.05 threshold (minimum adjusted p = {fmt(tests.p_bh.min())}). The sample is too small to rule out differences in AI literacy or learning experiences.")]):
        p.text(43,413+i*84,f"0{i+1}",12,TEAL,True)
        p.text(77,413+i*84,title,11,NAVY,True)
        p.para(433+i*84,body,77,476,size=10.1,maxlines=3)
    x = prior.iloc[0]
    conclusion = ("The association remained significant after correction. The survey cannot establish why participation differed." if pc[0]<.05 else
                  "The difference was not statistically significant after correction. The small counts preclude a firm conclusion about participation.")
    p.note("Prior participation by parental education",
           f"Participation was {x.higher_prior_course/x.higher_total:.1%} in the higher parental education group and {x.lower_prior_course/x.lower_total:.1%} in the lower group (adjusted p = {fmt(pc[0])}). "+conclusion)
    return p.save()


def build_hs(data=None):
    data = schools() if data is None else data
    return [hs_report(name, item) for name,item in data.items()]

def groups(df):
    return [df[df.year == year] for year in (2025, 2026)] + [df]


def offerings(df):
    return [df[df.offering == label] for label in COHORTS] + [df]


def means(df, keys):
    return np.array([part[keys].mean().values for part in groups(df)]).T


def heatmap(p, mat, edges):
    """Show every estimated edge once, with independent outlines for BH decisions."""
    size = min(32, 315/len(mat))
    sig = {(a,b) for a,b in edges.loc[edges.sig,["var1","var2"]].values}
    for i,col in enumerate(mat):
        y=219+i*size
        p.text(42,y+size*.63,f"{i+1:02d}   {NODES[col]}",9.6,INK,True,width=170)
        p.text(223+(i+.5)*size,208,i+1,9,GRAY,True,"center")
        for j in range(i+1):
            x=223+j*size
            val=mat.iloc[i,j]
            rgb = HexColor(TEAL if val>0 else PINK)
            v=abs(val)**.82
            fill=Color(*[1-(1-c)*v for c in (rgb.red,rgb.green,rgb.blue)])
            if (mat.columns[j],col) in sig:
                p.rect(x,y,size-1,size-1,NAVY)
                p.rect(x+2,y+2,size-5,size-5,fill)
            else:
                p.rect(x,y,size-1,size-1,LIGHT if i==j else fill)
            if i==j:
                p.text(x+(size-1)/2,y+size*.62,i+1,9,GRAY,True,"center")


NODES = dict(zip(SES+MED+FACT+["post_u","post_c","gain_u","gain_c"],
                  ["Parent education","Resources"]+EXP+["Understanding I","Confidence I",
                    "Understanding II","Confidence II","Understanding gain","Confidence gain"]))


def network_page(p, frame, cols, title, intro, note):
    mat,edges = network(frame,cols)
    p.page("Pooled network   /   n = "+str(len(frame)), title, intro)
    p.legend(177,["Positive","Negative","Outline = BH p below .05"],[TEAL,PINK,NAVY])
    heatmap(p,mat,edges)
    p.table(551,["Strongest partial correlations","r","p","BH p"],
            [[NODES[x.var1]+"  /  "+NODES[x.var2],f"{x.partial_r:+.2f}",fmt(x.p_value),fmt(x.p_adj)]
              for x in edges.nsmallest(3,"p_value").itertuples()], [304,64,67,76],step=23,size=9.2)
    p.note(f"Links meeting the BH threshold: {int(edges.sig.sum())} of {len(edges)}",note)


def build_hku(data=None):
    a,b,d = university() if data is None else data
    n=len(d)
    gains = [y+" gain" for y in OUT]
    post = [y+" post" for y in OUT]
    results = np.array([change(d,key) for key in gains])
    q=adjusted(results[:,4],"holm")
    w=adjusted(results[:,5],"holm")
    low, high = [d[split(d.SES)==s] for s in ["Lower","Higher"]]
    gaps = [contrast(high[y],low[y]) for y in gains]
    p = Report("HKU_2025_2026_Phases_I_II.pdf","HKU   /   2025 and 2026",15,BLUE)
    years = ["2025", "2026", "Pooled"]
    p.page("Part 1   /   Phase I   /   Full sample","AI literacy at baseline",
           "This study examines how socioeconomic status (SES) and learning experiences relate to AI literacy. Part 1 includes every baseline response from four course offerings. Part 2 follows students whose questionnaires could be linked across both phases.")
    p.metrics(172,[(len(a),"Baseline students"),(a.year.eq(2025).sum(),"2025 intake"),
                   (a.year.eq(2026).sum(),"2026 intake")])
    p.heading(294,"Mean AI literacy scores by intake, on a scale of 1 to 5")
    p.legend(326,years)
    p.bars(377,OUT+["All ten questions"],means(a,OUT+["ai_lit_score"]),step=66)
    p.para(571,"Understanding measures whether students recognised misleading claims about AI. Confidence measures their reported ability to respond to problems. We reversed the five misleading statements and averaged each set of five questions separately.",size=10.7)
    p.note("Baseline findings",
           f"Students averaged {a.Understanding.mean():.2f}/5 for understanding and {a.Confidence.mean():.2f}/5 for confidence. Both intakes reported higher confidence than understanding. These measures capture different aspects of literacy. Confidence alone cannot establish how well students understand AI.")

    p.page("Part 1   /   Phase I   /   Course profiles","Course profiles and AI literacy topics",
           "The same course number can refer to different intakes. We show each offering separately and calculate the pooled means across students. Prior AI coursework refers to a course taken at HKU before this survey.")
    p.table(173,["Year / course","Students","Prior AI","Share","Understanding","Confidence"],
            [[label,len(g),int(g[PRIOR].sum()),f"{g[PRIOR].mean():.0%}",f"{g.Understanding.mean():.2f}",f"{g.Confidence.mean():.2f}"]
             for label,g in zip(COHORTS+["Pooled"],offerings(a))],
            [100,71,66,56,116,102],step=26,size=9.1)
    p.heading(373,"Mean responses by topic across all four offerings")
    p.legend(402,OUT)
    p.bars(441,TOPICS,a[AI].mean().values.reshape(2,5).T,step=42,colors=COLORS[:2])
    p.note("Differences across topics and intakes",
           "Understanding was lowest for explaining AI decisions (3.10/5). Confidence was highest for writing prompts (4.22/5). Prior coursework varied considerably by intake. We retain all students and account for each year and course combination in the SES regressions.")

    p.page("Part 1   /   Phase I   /   Learning","Baseline learning experiences",
           "Five learning experiences might help explain differences in AI literacy. Each score averages two items from 1 to 5. Higher language difficulty indicates greater reliance on translation or more time needed to understand English-language materials.")
    p.legend(181,years)
    p.bars(228,EXP,means(a,MED),step=64)
    p.para(550,"Concept exposure describes prior familiarity with AI. Practical use includes trying prompts. Learning support includes peer discussions and informal help. Checking information means questioning an answer's reliability and considering what the system may have missed.",size=10.5)
    alphas = [f.cronbach_alpha(a[v]) for v in f.mediator_map.values()]
    p.note("Consistency of the paired responses",
           f"Cronbach's alpha ranged from {min(alphas):.2f} for learning support to {max(alphas):.2f} for language difficulty. Students answered the two language questions more consistently than the two support questions. Each pair covers a limited part of the experience.")

    p.page("Part 1   /   Phase I   /   Pathways","SES and the two AI scores",
           "We standardised both parents' education, income, home size, device access, internet quality and financial security across all 232 baseline students. We averaged these scores and rescaled the index to mean 0 and standard deviation (SD) 1.")
    base=np.array([model(a,y,"SES",CONTROLS) for y in OUT])
    p.heading(190,"Score difference per SD of SES within course offerings")
    p.table(208,["Outcome","Points","95% interval","p","Holm p"],
            [[y,f"{row[0]:+.3f}",ci(*row[1:3]),fmt(row[3]),fmt(adj)] for y,row,adj in zip(OUT,base,adjusted(base[:,3],"holm"))],
            [136,79,148,67,81],step=28)
    p.para(313,"Within offerings, a one-SD increase in SES corresponded to 0.11 points higher confidence. The association with understanding was uncertain. Linear models use HC3 robust errors. Holm correction covers both outcomes.",size=10.6)
    p.heading(386,"Could learning experiences help explain this pattern?")
    paths=pathways(a)
    p.forest(436, [y+" / "+x for y in OUT for x in ["use","language","checking"]],paths,step=28,digits=3)
    p.para(609,"Each estimate multiplies the SES-to-experience slope by the experience-to-score slope. The second model includes SES and all three experiences. Both models adjust for course offering.",size=10)
    p.note("All six indirect estimates include zero in their intervals",
           "We resampled students 5,000 times to estimate 95% intervals. The data did not clearly show that practice, language difficulty or checking explained the SES differences. Measuring all three at baseline also limits conclusions about which came first.")

    network_page(p,a,SES+MED+FACT,"Phase I associations in the full sample",
        "Each square compares two scores after accounting for all other scores in the map. Darker colours mean stronger links. Benjamini-Hochberg (BH) correction covers all pairs in each map separately. The network uses weighted AI and SES scores (page 15).",
        "Students who reported greater language difficulty tended to score lower on both AI measures. Students who more often checked information tended to score higher on both. These associations remained after BH adjustment. They do not establish cause and effect.")

    p.page("Part 2   /   Phases I and II   /   Linkage","Participation and follow-up",
           "We linked study codes within the same year and course after removing outer spaces and ignoring letter case. Each code had to identify one response per phase. Names and row order played no role.")
    p.metrics(171,[(len(a),"Baseline"),(len(b),"Follow-up"),(len(d),"Linked pairs")])
    p.table(273,["Year / course","Baseline","Follow-up","Linked","% of baseline"],
            [[label,len(x),len(y),len(z),f"{len(z)/len(x):.1%}"]
             for label,x,y,z in zip(COHORTS+["Pooled"],offerings(a),offerings(b),offerings(d))],
            [127,80,104,80,120],step=23)
    p.heading(454,"Baseline averages by follow-up status")
    keys = OUT + ["SES",MED[0]]
    p.table(474,["Baseline measure","Linked","Unlinked","Difference"],
            [[label,f"{d[k].mean():.2f}",f"{a.loc[~a.paired,k].mean():.2f}",
              f"{d[k].mean()-a.loc[~a.paired,k].mean():+.2f}"]
              for k,label in zip(keys,OUT+["SES in standard units","Concept exposure"])],
            [207,94,101,109],step=27)
    p.note("Who contributed to the change estimates",
           f"Of {len(b)-n} unlinked follow-ups, {b.id.eq('').sum()} had blank codes and {len(b)-n-b.id.eq('').sum()} lacked a match. The {n} linked students reported more prior concept exposure and higher confidence at baseline than the other students. Their progress may differ from that of the full sample.")

    p.page("Part 2   /   Paired outcomes","AI literacy before and after teaching",
           "Both bars in each row describe the same students. The course profiles show observed changes. All statistical tests of change combine the linked students across the four offerings.")
    for i,y in enumerate(OUT):
        offset=i*246
        p.heading(176+offset,y+"   /   average out of 5")
        p.legend(202+offset,["Baseline","Follow-up"],[BLUE,TEAL])
        parts = offerings(d)
        p.bars(232+offset,[f"{c} (n={len(g)})" for c,g in zip(COHORTS+["Pooled"],parts)],
               [g[[y,y+" post"]].mean().values for g in parts],step=34,colors=[BLUE,TEAL],decimals=3)
    p.note("Overall changes",
           f"Mean understanding increased by {results[0,0]:.2f} points and confidence by {results[1,0]:.2f} points. Understanding increased in three of the four offerings. Unequal participation and small numbers in several courses limit comparisons between offerings.")

    p.page("Part 2   /   Paired items","Changes by AI literacy topic",
           "Questions at the two waves addressed the same five topics through different scenarios. We aligned items by topic and response type. The bars show the change in topic means among linked students. Differences can reflect both learning and question difficulty.")
    p.legend(185,OUT)
    diffs = (d[list(f.AI_EFA_ITEMS_POST)].mean().values-d[AI].mean().values).reshape(2,5).T
    for i,(topic,row) in enumerate(zip(TOPICS,diffs)):
        y=232+i*55
        p.text(42,y+3,topic,10,INK,True)
        p.line(246,y-24,246,y+24,GRAY)
        for j,val in enumerate(row):
            yy=y+18*j-9
            p.rect(246+min(0,val)*240,yy-5,abs(val)*240,10,COLORS[j],2)
            p.text(549,yy+3,f"{val:+.2f}",9.6,COLORS[j],True,"right")
    p.text(246,496,"0",10,GRAY,True,"center")
    p.heading(534,"A new scenario can change what an item measures")
    p.para(561,"The AI reasoning question moved from explaining one system to comparing the rules behind two systems. The input question moved from wording changes to recognising dogs in different lighting. These are topic comparisons, with no assurance of equal difficulty.",size=10.5)
    p.note("The sixth follow-up question needs special attention",
           "The follow-up asks whether simply removing sensitive attributes eliminates bias. Its questionnaire marks the statement as reverse-keyed. That question tests a belief about bias, while the baseline question asks whether the student would inspect the training data.")

    p.page("Part 2   /   Paired tests","Estimated changes and uncertainty",
           "A two-sided paired t-test compares each student's follow-up and baseline scores. Holm adjustment covers the two outcomes. The 2025 notebook also tested for improvement using one-sided Wilcoxon signed ranks. We repeat that check separately.")
    p.heading(187,"Mean gain on the five-point scale")
    p.forest(242,OUT,results,step=40)
    p.table(322,["Outcome","Up / tie / down","Cohen dz","t p","Holm p","Rank adj."],
            [[y,f"{(d[k]>0).sum()} / {(d[k]==0).sum()} / {(d[k]<0).sum()}",f"{row[3]:.2f}",
              fmt(row[4]),fmt(qq),fmt(ww)] for y,k,row,qq,ww in zip(OUT,gains,results,q,w)],
            [117,112,78,53,68,83],step=28,size=9.1)
    p.para(431,"Cohen's dz divides the mean gain by the spread of individual changes. The final column gives Holm-adjusted p-values for the one-sided rank tests using a normal approximation.",size=10)
    p.heading(506,"Confidence depends on the scoring decision")
    sens = [results[1],change(d,"without6"),change(d,"forward")]
    p.table(525,["Scoring of the training-data pair","Gain","95% interval"],
            [[s,f"{x[0]:+.2f}",ci(*x[1:3])] for s,x in zip(["Reverse item 6 as specified","Omit the pair at both waves","Forward key from 2025 code"],sens)],
            [261,85,165],step=26)
    p.note("The strongest evidence concerns understanding",
           f"Both paired tests support an increase in understanding. Only omitting the training-data pair gives a clear increase in confidence. The five baseline confidence items showed low consistency among linked students (Cronbach's alpha {f.cronbach_alpha(d[AI[5:]]):.2f}). Interpret the confidence score with care.")

    p.page("Equity   /   observed gaps","Changes in the SES gaps",
           f"We split the linked students at their baseline SES median and kept them in the same group at follow-up. The lower group has {len(low)} students and the higher group has {len(high)}. A smaller absolute gap means closer group averages.")
    p.legend(187,["Lower SES","Higher SES"],[BLUE,ORANGE])
    for i,y in enumerate(OUT):
        x=57+i*266
        p.text(x+102,226,y,12,NAVY,True,"center")
        for tick in [3,3.5,4,4.5]:
            yy=435-(tick-3)*125
            p.text(x+4,yy+3,f"{tick:.1f}",9,GRAY,False,"right")
            p.line(x+10,yy,x+202,yy)
        for j,group in enumerate([low,high]):
            values = group[[y,y+" post"]].mean().values
            yy = 435-(values-3)*125
            p.line(x+51,yy[0],x+172,yy[1],COLORS[j],2.4)
            for k in [0,1]:
                xx=x+51+121*k
                p.dot(xx,yy[k],COLORS[j],4)
                offset = 4 * np.sign(yy[k] - (435 - (d[[y, y+" post"]].mean().iloc[k]-3)*125))
                p.text(xx+(-9 if not k else 9), yy[k]+3+offset, f"{values[k]:.2f}",9,COLORS[j],True,"right" if not k else "left")
        for j,tick in enumerate(["Baseline","Follow-up"]):
            p.text(x+51+121*j,461,tick,10,GRAY,True,"center")
    p.heading(506,"Signed gaps in points, higher SES minus lower SES")
    p.table(525,["Outcome","Baseline","Follow-up","Change","95% interval"],
            [[y,f"{high[y].mean()-low[y].mean():+.2f}",f"{high[k].mean()-low[k].mean():+.2f}",
              f"{x[0]:+.2f}",ci(*x[1:3])] for y,k,x in zip(OUT,post,gaps)],
            [123,81,89,72,146],step=32)
    before = high.Understanding.mean()-low.Understanding.mean()
    after = high[post[0]].mean()-low[post[0]].mean()
    p.note("The two outcomes showed different patterns",
           f"The understanding gap increased from {before:.2f} to {after:.2f} points, while the confidence gap decreased from 0.23 to 0.16 points. Both intervals for the change include zero. The results cannot establish whether either SES gap changed.")

    p.page("Equity   /   pooled tests","Testing the change in the gap",
           "The key test compares gains directly. A clear gain in one group and an uncertain gain in the other would still leave the difference between them unresolved. We also examine SES as a continuous score to avoid relying on the median split.")
    p.heading(182,"Paired t-tests within SES groups")
    rows=[]
    for y in gains:
        for name,g in zip(["Lower","Higher"],[low,high]):
            v=g[y]
            rows.append([y.split()[0]+" / "+name,f"{v.mean():+.2f}",ci(*interval(v)),fmt(stats.ttest_1samp(v,0).pvalue)])
    p.table(199,["Outcome / SES","Gain","95% interval","Raw p"],rows,[205,73,151,82],step=24)
    p.heading(357,"Welch tests of gains between groups")
    p.table(374,["Higher minus lower","Gain gap","Hedges g","p","Holm p"],
            [[y,f"{x[0]:+.2f}",f"{x[3]:+.2f}",fmt(x[4]),fmt(adj)] for y,x,adj in zip(OUT,gaps,adjusted([x[4] for x in gaps],"holm"))],
            [168,98,95,68,82],step=26)
    p.heading(489,"Continuous SES, adjusted for course offering")
    regs=[model(d,y+" gain","SES",CONTROLS) for y in OUT]+[model(d,y+" post","SES",[y]+CONTROLS) for y in OUT]
    p.table(507,["Model / outcome","Per SD","95% interval","Raw p"],
            [[label,f"{x[0]:+.3f}",ci(*x[1:3]),fmt(x[3])] for label,x in zip(["Gain / understanding","Gain / confidence","ANCOVA / understanding","ANCOVA / confidence"],regs)],
            [207,84,139,81],step=25)
    p.note("No clear difference in gains by SES",
           "The higher-SES group gained 0.25 more points in understanding (Holm p = 0.281). All four regression intervals include zero. ANCOVA compares follow-up scores at the same starting score. Hedges' g expresses the gain gap in standard deviation units.")

    p.page("Part 2   /   Learning experiences","Learning experiences and progress",
           "Following the earlier analysis, we compared gains by informal learning support and language difficulty. Each split uses the linked students' baseline median, with ties in the lower group. Small subgroups make the estimates imprecise.")
    rows=[]
    for label,col in zip(["Support","Language"],MED[2:4]):
        lo,hi=d[split(d[col])=="Lower"],d[split(d[col])=="Higher"]
        for y in gains:
            x=contrast(hi[y],lo[y])
            rows.append([label+" / "+y.split()[0],f"{len(lo)} / {len(hi)}",f"{x[0]:+.2f}",ci(*x[1:3]),fmt(x[4])])
    p.heading(188,"Welch tests of gain differences, higher minus lower")
    p.table(208,["Split / outcome","Low / high","Gap","95% interval","Raw p"],rows,
            [167,89,58,128,69],step=27,size=9.2)
    p.para(371,"Students reporting more language difficulty gained 0.26 points more in understanding on average. The interval includes both negative and positive differences, so the direction of this relationship remains uncertain.",size=10.5)
    p.heading(457,"Follow-up understanding at the same starting score")
    reg=[model(d,post[0],x,[OUT[0]]) for x in MED[3:]]
    p.table(477,["Baseline experience","Slope","95% interval","p","Holm p"],
            [[y,f"{x[0]:+.2f}",ci(*x[1:3]),fmt(x[3]),fmt(adj)] for y,x,adj in zip(EXP[3:],reg,adjusted([x[3] for x in reg],"holm"))],
            [165,63,143,63,77],step=29)
    p.para(593,"Separate linear regressions estimate the difference per point of each experience, controlling for baseline understanding. The intervals use HC3 robust errors.",size=10)
    p.note("Checking information and later understanding",
           f"At the same starting score, a one-point increase in checking information was associated with {reg[1][0]:.2f} points higher follow-up understanding (Holm p = {fmt(adjusted([x[3] for x in reg],'holm')[1])}). This association does not show that checking caused the improvement.")

    network_page(p,d,SES+MED+FACT+["post_u","post_c"],"Connections across both waves",
        "I marks baseline and II marks follow-up. Each partial correlation accounts for the nine other variables. A darker square signals a stronger relationship. The same baseline weights were used at both phases for all 61 linked students.",
        "Students with higher baseline understanding tended to retain higher scores at follow-up. Parental education and household resources also rose together. No individual learning experience had a clear link to follow-up scores after controlling for the full network.")
    network_page(p,d,SES+MED+["gain_u","gain_c"],"Connections with individual gains",
        "Here the last two rows show changes in weighted AI scores. We apply the same baseline factor weights at both waves before subtracting. The map controls for seven other variables per link. The paired tests use simpler five-item means.",
        "Only parental education and household resources remained linked after adjustment. Resources and learning support each had an adjusted p-value of 0.051 for understanding gains. Neither met the 0.05 threshold.")

    p.page("Evidence summary","What the results support",
           "Understanding improved among the students who answered both surveys. The higher-SES group gained 0.40 points in understanding and the lower group gained 0.15. The difference was uncertain. We found no clear evidence that teaching narrowed the SES gap.")
    p.heading(182,"Do other analysis choices change the conclusion?")
    sensitivity=[]
    for y in gains:
        cut=a.SES.median()
        contrast1=contrast(d.loc[d.SES>cut,y],d.loc[d.SES<=cut,y])
        slope=model(d,y,"SES",CONTROLS+[PRIOR])
        sensitivity.extend([[y.split()[0]+" / baseline split",f"{contrast1[0]:+.2f}",ci(*contrast1[1:3])],
                            [y.split()[0]+" / adjusted slope",f"{slope[0]:+.2f}",ci(*slope[1:3])]])
    p.table(201,["Gain comparison","Estimate","95% interval"],sensitivity,[245,95,171],step=25)
    p.para(350,"The full baseline median places 33 linked students in the lower group and 28 in the higher group. Adjusted slopes use continuous SES and account for course offering and previous AI coursework. All four intervals include zero.",size=10.4)
    p.heading(439,"How the study plan was applied")
    p.para(466,"The proposal calls for propensity matching and tracking engagement. The files lack engagement records, an untreated group and enough background information to match comparable students across SES groups. We linked each student's responses to measure change. We cannot isolate the teaching effect.",size=10.5,maxlines=5)
    p.para(567,"Network scores use separate two-factor models for AI and SES fitted to the pooled 2025 and 2026 baseline (minimum residuals, oblimin rotation). SES factors use parent education, income, financial strain, space, housing and school type. The family index on page 4 is used for gap tests.",size=10.3)
    p.note("Reading the evidence together",
           "Higher SES was associated with greater confidence at baseline. Students who reported checking information more often had higher follow-up understanding at the same baseline score. The full network did not show a separate link between checking and gains.")
    return p.save()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["all","hs","hku"], nargs="?", default="all")
    target=parser.parse_args().target
    if target in ["all","hs"]:
        build_hs()
    if target in ["all","hku"]:
        build_hku()

