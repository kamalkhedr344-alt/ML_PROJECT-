"""Run beside your own trusted phishing_model.joblib from notebook cell 19."""
from pathlib import Path
import re
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="PhishScope | Website analysis",page_icon="🛡️",layout="wide")
st.markdown("""<style>
.block-container{max-width:1360px;padding-top:3.4rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:#212224}
[data-testid="stMetricValue"]{font-size:clamp(23px,2.2vw,34px);font-weight:550}
[data-testid="stMetricLabel"] p{color:#bfc6ca}
h1,h2,h3{letter-spacing:-.025em}
div[data-baseweb="tab-list"]{gap:1.5rem}
div[data-baseweb="tab"]{font-weight:600}
[data-testid="stSidebar"] [data-baseweb="select"]>div{background:#313337}
@media(max-width:760px){.block-container{padding-top:4rem} div[data-baseweb="tab-list"]{gap:1rem}}
</style>""",unsafe_allow_html=True)
fields="""URLLength DomainLength IsDomainIP TLD CharContinuationRate TLDLength NoOfSubDomain HasObfuscation NoOfObfuscatedChar ObfuscationRatio NoOfLettersInURL LetterRatioInURL NoOfDegitsInURL DegitRatioInURL NoOfEqualsInURL NoOfQMarkInURL NoOfAmpersandInURL NoOfOtherSpecialCharsInURL SpacialCharRatioInURL IsHTTPS LineOfCode LargestLineLength HasTitle DomainTitleMatchScore URLTitleMatchScore HasFavicon Robots IsResponsive NoOfURLRedirect NoOfSelfRedirect HasDescription NoOfPopup NoOfiFrame HasExternalFormSubmit HasSocialNet HasSubmitButton HasHiddenFields HasPasswordField Bank Pay Crypto HasCopyrightInfo NoOfImage NoOfCSS NoOfJS NoOfSelfRef NoOfEmptyRef NoOfExternalRef""".split()
# Two attribute-only examples from PhiUSIIL, UCI dataset 967, CC BY 4.0.
examples=pd.DataFrame([[31, 24, 0, 'com', 1.0, 3, 1, 0, 0, 0.0, 18, 0.581, 0, 0.0, 0, 0, 0, 1, 0.032, 1, 558, 9381, 1, 0.0, 0.0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 34, 20, 28, 119, 0, 124], [22, 16, 0, 'com', 1.0, 3, 1, 0, 0, 0.0, 10, 0.455, 0, 0.0, 0, 0, 0, 1, 0.045, 0, 2, 87, 0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]],columns=fields)

@st.cache_resource
def load(path,modified):
    return joblib.load(path)

try:
    path=Path(__file__).with_name("phishing_model.joblib")
    bundle=load(path,path.stat().st_mtime_ns)
    model=bundle["model"]
    cols=list(bundle["features"])
    ref=bundle["reference"]
    tlds=sorted(set(str(v).lower().strip() for v in bundle["tld_options"]))
    if (sorted(cols)!=sorted(fields) or cols!=list(model.feature_names_in_) or
        set(cols)!=set(ref) or list(model.classes_)!=[0,1]):
        raise ValueError("Expected the 48-field pipeline from notebook cell 19.")
except Exception as exc:
    model=None
    model_error=str(exc)

binary=set("""NoOfURLRedirect NoOfSelfRedirect IsDomainIP HasObfuscation IsHTTPS HasTitle HasFavicon Robots IsResponsive HasDescription HasExternalFormSubmit HasSocialNet HasSubmitButton HasHiddenFields HasPasswordField Bank Pay Crypto HasCopyrightInfo""".split())
def title(c):
    c=c.replace("Degit","Digit").replace("Spacial","Special").replace("NoOf","Number of ")
    return re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])"," ",c)

def bounds(c):
    if c in binary: return 0,1,True
    if c.endswith(("Rate","Ratio")) or "RatioInURL" in c: return 0,1,False
    if c.endswith("Score"): return 0,100,False
    return int(c in ["URLLength","DomainLength","TLDLength"]),None,True

def validate(frame):
    if sorted(frame.columns)!=sorted(cols):
        raise ValueError("Use exactly the 48 template columns. Remove labels and identifiers.")
    if not 1<=len(frame)<=5000: raise ValueError("Enter 1 to 5,000 records.")
    x=frame[cols].copy()
    for c in cols:
        if c=="TLD":
            v=x[c].astype("string").str.strip().str.lower()
            bad=~v.isin(tlds)
            rule="a known extension such as com"
        else:
            lo,hi,whole=bounds(c)
            v=pd.to_numeric(x[c],errors="coerce")
            bad=~np.isfinite(v)|(v<lo)
            if hi is not None: bad|=v>hi
            if whole: bad|=v%1!=0
            rule=("an integer" if whole else "a number")+f" ≥ {lo}"+(f" and ≤ {hi}" if hi is not None else "")
        if bad.any():
            raise ValueError(f"Record {np.flatnonzero(bad)[0]+1} • {title(c)} requires {rule}.")
        x[c]=v
    for c in ["DomainLength","NoOfLettersInURL","NoOfDegitsInURL","NoOfObfuscatedChar"]:
        bad=x[c]>x.URLLength
        if bad.any(): raise ValueError(f"Record {np.flatnonzero(bad)[0]+1} • {title(c)} exceeds URL length.")
    return x

def explain(row):
    batch=pd.concat([row]*(len(cols)+1),ignore_index=True)
    for i,c in enumerate(cols,1):
        batch.loc[i,c]=ref[c]
    scores=model.predict_proba(batch)[:,1]
    delta=pd.Series(100*(scores[0]-scores[1:]),index=cols)
    return scores[0]*100,delta

ROOT=Path(__file__).parent
TEAL,BLUE,RED="#159d85","#5986d5","#ff696d"
@st.cache_data
def read_data(file,stamp):
    fields_eda="TLD URLLength DomainLength NoOfSubDomain IsHTTPS HasTitle HasSocialNet HasCopyrightInfo HasPasswordField IsResponsive label".split()
    a=pd.read_csv(file,usecols=fields_eda)
    if not a.label.isin([0,1]).all() or a.empty: raise ValueError("Expected PhiUSIIL labels 0 and 1.")
    a.TLD=a.TLD.fillna("Unknown").str.lower()
    a["Phishing"]=1-a.label
    return a

def chart(fig,key,h=310,percent=False):
    fig.update_layout(height=h,margin=dict(l=62,r=26,t=38,b=58),paper_bgcolor="#141516",
        plot_bgcolor="#141516",font=dict(color="#cdd2d6",size=12),hoverlabel=dict(bgcolor="#303337"),
        legend=dict(orientation="h",y=1.03,yanchor="bottom"),bargap=.28)
    fig.update_yaxes(gridcolor="#292c2f",zeroline=False)
    fig.update_xaxes(showgrid=False,automargin=True)
    fig.update_yaxes(automargin=True)
    if percent: fig.update_yaxes(ticksuffix="%",rangemode="tozero")
    st.plotly_chart(fig,theme=None,key=key,config={"displaylogo":False})

def bar(series,key,pct=False):
    f=go.Figure(go.Bar(x=series.index.astype(str),y=series.values,marker_color=TEAL,
        text=[f"{v:.1f}%" if pct else f"{v:,.2f}".rstrip("0").rstrip(".") for v in series],textposition="outside",
        cliponaxis=False,hovertemplate="%{x} · %{text}<extra></extra>"))
    f.update_yaxes(range=[0,max(1,series.max()*1.18)])
    f.update_xaxes(type="category")
    chart(f,key,285,pct)

def result(row):
    score,impact=explain(row)
    flag=model.predict(row)[0]==1
    st.divider()
    l,r=st.columns([1,2])
    with l:
        st.subheader("Prediction")
        st.metric("Phishing score out of 100",f"{score:.2f}")
        st.progress(min(1.,max(0.,score/100)))
        (st.warning if flag else st.info)("Predicted phishing" if flag else "Predicted legitimate")
        st.caption("Uncalibrated score. Even a low score cannot establish safety.")
    with r:
        st.subheader("Which features influenced this score?")
        top=impact[impact.abs()>1e-8].sort_values(key=abs).tail(7)
        if len(top):
            chart(go.Figure(go.Bar(x=top.values,y=[title(c) for c in top.index],orientation='h',
                marker_color=[RED if v>0 else TEAL for v in top],hovertemplate="%{y} · %{x:+.3f} points<extra></extra>")),"local",265)
        else: st.info("No change from replacing individual inputs.")
    st.caption("Red increases the score and teal decreases it relative to a training median or mode. Each change is measured separately. Effects may overlap.")
    with st.expander("All 48 feature comparisons"):
        st.dataframe(pd.DataFrame({"Input":row.iloc[0].astype(str),"Reference":pd.Series(ref).astype(str),"Impact":impact.round(4)}))

with st.sidebar:
    st.header("Filters")
    sources={"UCI · original data":ROOT/"overview.csv.gz"}
    if (ROOT/"PhiUSIIL_Cleaned.csv").exists():
        sources={"Notebook · cleaned data":ROOT/"PhiUSIIL_Cleaned.csv",**sources}
    file=sources[st.selectbox("Data source",list(sources))]
    try: raw=read_data(file,file.stat().st_mtime_ns)
    except Exception as err:
        st.error(f"Check dashboard data file. {err}")
        st.stop()
    tld=st.multiselect("Domain extensions",raw.TLD.value_counts().index.tolist(),placeholder="All extensions")
    protocol=st.radio("Connection",["All","HTTPS","No HTTPS"],horizontal=True)
    maxlen=int(raw.URLLength.max())
    bounds_url=st.slider("URL length in characters",0,maxlen,(0,maxlen))
    min_n=st.number_input("Minimum records per chart group",1,50000,25)
    st.caption("Filters update Overview, Patterns and Heatmap. The minimum applies to chart groups only. Missing lengths stay in the totals at full range.")
    st.divider()
    st.caption("Random Forest  ·  48 features")
    if model is not None: st.success("Model connected")
    else: st.warning("Analytics only · add your trained model")
d=raw
if tld: d=d[d.TLD.isin(tld)]
if protocol!="All": d=d[d.IsHTTPS==int(protocol=="HTTPS")]
if tuple(bounds_url)!=(0,maxlen): d=d[d.URLLength.between(*bounds_url)]
st.title("🛡️ Phishing Website Analysis")
st.caption("Explore website attributes, compare phishing patterns and score precomputed profiles with Random Forest.")
metrics=st.columns(5)
for w,(k,v) in zip(metrics,[("Websites",f"{len(d):,}"),("Phishing",f"{d.Phishing.sum():,}"),("Phishing share",f"{d.Phishing.mean():.1%}" if len(d) else "—"),("HTTPS usage",f"{d.IsHTTPS.mean():.1%}" if len(d) else "—"),("Domain extensions",f"{d.TLD.nunique():,}")]):
    w.metric(k,v)
overview,patterns,heat,analysis,predict=st.tabs(["Overview","Patterns","Heatmap","Model results","Score websites"])
with overview:
    st.subheader("Which domain extensions have the highest phishing share?")
    g=d.groupby("TLD").Phishing.agg(["size","mean"])
    g=g[g["size"]>=min_n].nlargest(10,"size").sort_values("mean",ascending=False)
    if len(g): bar(100*g["mean"],"extensions",True)
    else: st.info("No groups meet the minimum. Lower it or broaden the filters.")
    st.caption("Ranked within the ten most frequent eligible extensions. Percentages describe this dataset only.")
    st.subheader("How do website characteristics change with URL length?")
    step=st.radio("Group lengths by", [10,20,50],horizontal=True,format_func=lambda i:f"{i} characters")
    lengths=d.URLLength.floordiv(step)*step
    z=d.groupby(lengths)[["Phishing","IsHTTPS","HasTitle"]].mean().mul(100)
    z=z.loc[lengths.value_counts().reindex(z.index)>=min_n]
    if len(z):
        f=go.Figure()
        for c,name,color in zip(z,["Phishing","HTTPS","Page title"],[BLUE,TEAL,"#eeb65c"]):
            f.add_scatter(x=z.index,y=z[c],name=name,line_color=color,mode="lines+markers",hovertemplate="%{y:.1f}%")
        f.update_layout(hovermode="x unified",xaxis_title="URL length · start of interval")
        chart(f,"length",315,True)
    else: st.info("No length groups meet the current minimum.")
    with st.expander("View extension counts"):
        st.dataframe(g.rename(columns={"size":"Records","mean":"Phishing fraction"}))
with patterns:
    st.subheader("How do phishing and legitimate pages differ?")
    attrs={"IsHTTPS":"HTTPS","HasTitle":"Page title","HasSocialNet":"Social links","HasCopyrightInfo":"Copyright","HasPasswordField":"Password field","IsResponsive":"Responsive"}
    f=go.Figure()
    for k,name,color in [(0,"Legitimate",TEAL),(1,"Phishing",BLUE)]:
        a=d[d.Phishing==k]
        if len(a)>=min_n:
            f.add_bar(x=list(attrs.values()),y=a[list(attrs)].mean()*100,name=name,marker_color=color,texttemplate="%{y:.1f}%",textposition="outside",cliponaxis=False)
    if len(f.data):
        f.update_yaxes(range=[0,118])
        chart(f,"pairs",375,True)
    else: st.info("No class meets the minimum.")
    st.caption("Each bar shows the percentage of records in a class with that attribute.")
    left,right=st.columns(2)
    for w,key,name in [(left,"URLLength","Median URL length"),(right,"DomainLength","Median domain length")]:
        with w:
            st.subheader(name)
            a=d.groupby("TLD")[key].agg(["size","median"]).dropna()
            a=a[a["size"]>=min_n].nlargest(7,"size")
            if len(a): bar(a["median"],key)
            else: st.info("No eligible groups.")
with heat:
    st.subheader("Where is phishing more frequent?")
    st.caption("Phishing share by URL length and number of subdomains. Blank cells have too few observations. Hover for counts.")
    a=d.dropna(subset=["URLLength","NoOfSubDomain"])
    if len(a):
        x=pd.cut(a.URLLength,[-1,19,29,39,49,59,79,99,149,199,np.inf],labels=["0–19","20–29","30–39","40–49","50–59","60–79","80–99","100–149","150–199","200+"])
        y=a.NoOfSubDomain.clip(upper=5).astype(int)
        cells=a.groupby([y,x],observed=False).Phishing.agg(["size","mean"])
        n=cells["size"].unstack().reindex(range(6),fill_value=0)
        val=cells["mean"].unstack().reindex(range(6)).where(n>=min_n)*100
        if val.notna().any().any():
            f=go.Figure(go.Heatmap(z=val.values,x=list(val.columns),y=["0","1","2","3","4","5+"],customdata=n.values,
              colorscale="RdBu_r",zmin=0,zmax=100,xgap=2,ygap=2,hoverongaps=False,colorbar=dict(ticksuffix="%"),
              hovertemplate="URL length %{x}<br>Subdomains %{y}<br>%{z:.1f}% phishing · %{customdata:,} records<extra></extra>"))
            f.update_layout(xaxis_title="URL length",yaxis_title="Subdomains",yaxis_type="category")
            chart(f,"heatmap",410)
        else: st.info("Lower the minimum group size to see cells.")
    else: st.info("No matching records with both measurements.")
    st.subheader("Which measurements move together?")
    cor=a[["URLLength","DomainLength","NoOfSubDomain","IsHTTPS","HasTitle","HasSocialNet","Phishing"]].corr()
    chart(go.Figure(go.Heatmap(x=cor.columns,y=cor.index,z=cor.values,colorscale="RdBu_r",zmin=-1,zmax=1,texttemplate="%{z:.2f}",xgap=1,ygap=1)),"cor",445)
    st.caption("Pearson correlations use available pairs. Constant features have undefined correlations.")
with analysis:
    st.subheader("A. Phishing detection · classification")
    st.caption("Fixed notebook results. The comparisons below use the reported three-fold validation scores. Sidebar filters do not alter them.")
    scores=pd.DataFrame({"Model":["Logistic Regression","Decision Tree","Random Forest"],"Default F1":[.999189,.998476,.999734],"Tuned F1":[.999263,.998476,.999765]}).set_index("Model")
    st.dataframe(scores.style.format("{:.6f}").highlight_max(color="#196354"),width="stretch")
    st.subheader("Confusion matrix · Random Forest")
    a,b=st.columns([3,2])
    with a:
        f=go.Figure(go.Heatmap(x=["Legitimate","Phishing"],y=["Legitimate","Phishing"],z=[[26970,0],[8,20181]],colorscale="Blues",showscale=False,texttemplate="%{z:,}",textfont_size=19,xgap=3,ygap=3))
        f.update_layout(yaxis_autorange="reversed",xaxis_title="Predicted",yaxis_title="Actual")
        chart(f,"cm",345)
    with b:
        st.markdown("**Test results · 47,159 websites**")
        st.table(pd.DataFrame({"Metric":["Accuracy","Precision","Recall","F1","ROC-AUC"],"Score":["99.983%","100%","99.960%","99.980%","0.99999"]}).set_index("Metric"))
        st.caption("8 missed phishing sites and 0 false alarms.")
    st.subheader("How much did tuning change F1?")
    bar((scores["Tuned F1"]-scores["Default F1"])*10000,"gain")
    st.caption("Approximate gain in basis points from rounded scores. One basis point equals 0.01 percentage points.")
    st.subheader("B. What does the loaded model rely on?")
    if model is None: st.info("Connect your trained pipeline for live feature importance.")
    else:
        labels=model.named_steps["preprocessing"].get_feature_names_out()
        weights=pd.Series(model.named_steps["classifier"].feature_importances_,index=[n.split("__",1)[-1] for n in labels])
        weights=weights.groupby(lambda n:"TLD" if n.startswith("TLD_") else n).sum().nlargest(10)
        bar(100*weights,"importance",True)
        st.caption("Forest impurity importance, grouped across TLD indicators. This measure can favor features with many possible split points. The notebook also reports permutation importance.")
    with st.expander("How to interpret these results"):
        st.write("The model was selected by mean phishing F1 on grouped training folds. The notebook used simulated cleaning errors. HTTPS use varies sharply by class, so collection bias may limit real-world performance. Recheck all static metrics after retraining.")
with predict:
    def header(text,desc):
        st.subheader(text)
        st.caption(desc)
    if model is None:
        st.warning("Place your trusted phishing_model.joblib beside app.py, then refresh.")
        st.caption(model_error)
    else:
        mode=st.radio("Input method",["Demo","Manual entry","CSV upload"],horizontal=True)
        if mode=="Demo":
            choice=st.selectbox("Example profile",["A · Legitimate","B · Phishing"])
            st.caption("These labeled examples may overlap training data. No live website is visited.")
            result(validate(examples.iloc[[int(choice.startswith("B"))]]))
        elif mode=="Manual entry":
            header("Manual assessment","Choose an example to edit or enter all 48 attributes. Results reflect the last submission.")
            source=st.selectbox("Start with",["Blank form","Example A","Example B"])
            row={} if source=="Blank form" else examples.iloc[int(source=="Example B")].to_dict()
            values={}
            with st.form("input"):
                for start,end,heading in [(0,10,"Domain and address"),(10,20,"URL composition"),(20,33,"Page structure"),(33,42,"Forms and content"),(42,48,"Resources and links")]:
                    with st.expander(heading,expanded=start==0):
                        grid=st.columns(2)
                        for i,c in enumerate(fields[start:end]):
                            w=grid[i%2]
                            v=row.get(c)
                            key=source+c
                            if c=="TLD" or c in binary:
                                opts=tlds if c=="TLD" else [0,1]
                                values[c]=w.selectbox(title(c),opts,index=opts.index(v) if v in opts else None,key=key,
                                    format_func=str if c=="TLD" else lambda x:["No","Yes"][x])
                            else:
                                lo,hi,whole=bounds(c)
                                cast=int if whole else float
                                values[c]=w.number_input(title(c),min_value=cast(lo),max_value=None if hi is None else cast(hi),
                                    value=None if v is None else cast(v),step=1 if whole else 0.001,key=key)
                run=st.form_submit_button("Score profile",type="primary")
            if run:
                try: result(validate(pd.DataFrame([values])))
                except ValueError as exc: st.error(str(exc))
        elif mode=="CSV upload":
            header("Batch scoring","Score a CSV file locally and inspect any individual prediction.")
            st.write("Upload up to 5,000 complete profiles. The template contains two editable examples.")
            st.download_button("Download CSV template",examples[cols].to_csv(index=False),"profiles.csv","text/csv")
            upload=st.file_uploader("CSV with 48 features",type="csv")
            if upload:
                try:
                    x=validate(pd.read_csv(upload,nrows=5001))
                    out=pd.DataFrame({"Record":range(1,len(x)+1),"Score":(model.predict_proba(x)[:,1]*100).round(3),
                                      "Prediction":np.where(model.predict(x)==1,"Phishing","Legitimate")})
                    st.dataframe(out,hide_index=True)
                    st.download_button("Download results",out.to_csv(index=False),"scores.csv","text/csv")
                    i=st.number_input("Explain record",1,len(x),1)
                    result(x.iloc[[i-1]])
                except (ValueError,UnicodeError) as exc: st.error(str(exc))
st.divider()
st.caption("Attribute examples adapted from [PhiUSIIL · UCI 967](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) • Prasad and Chandra • [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)")
