import streamlit as st
import sqlite3, json, math, tempfile
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import cv2
from PIL import Image

APP = Path(__file__).parent
DB = APP / "roadvision.db"
MEDIA = APP / "evidence"
MEDIA.mkdir(exist_ok=True)

st.set_page_config(page_title="RoadVision AI", page_icon="🛣️", layout="wide")
CLASSES = {"D00":"Longitudinal crack", "D10":"Transverse crack",
           "D20":"Alligator crack", "D40":"Pothole"}
STATUSES = ["New", "Verified", "Reported", "Repaired", "Dismissed"]

def connect():
    return sqlite3.connect(DB)

def setup():
    with connect() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS events(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            detected_at TEXT, damage_class TEXT, confidence REAL,
            source TEXT, image_path TEXT, bbox TEXT,
            latitude REAL, longitude REAL, status TEXT DEFAULT 'New',
            reviewer TEXT DEFAULT '')""")
setup()

def read_events():
    with connect() as c:
        return pd.read_sql_query("SELECT * FROM events ORDER BY id DESC", c)

def distance_m(a,b,c,d):
    r=6371000
    p1,p2=math.radians(a),math.radians(c)
    dp=math.radians(c-a); dl=math.radians(d-b)
    h=math.sin(dp/2)**2+math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2*r*math.asin(math.sqrt(h))


def road_echo(df, radius=30):
    """Group same-class GPS observations within radius metres."""

    columns = [
        "Damage type",
        "Repeat observations",
        "RoadEcho index",
        "Signal",
        "Open events",
        "Latitude",
        "Longitude",
        "Event IDs"
    ]

    if df.empty:
        return pd.DataFrame(columns=columns)

    d = df.dropna(subset=["latitude", "longitude"])
    d = d[(d.latitude != 0) & (d.longitude != 0)]

    if d.empty:
        return pd.DataFrame(columns=columns)

    groups = []

    for _, e in d.sort_values("detected_at").iterrows():
        found = None

        for g in groups:
            if g["class"] == e.damage_class and distance_m(
                g["lat"], g["lon"],
                float(e.latitude), float(e.longitude)
            ) <= radius:
                found = g
                break

        if found is None:
            groups.append({
                "class": e.damage_class,
                "lat": float(e.latitude),
                "lon": float(e.longitude),
                "ids": [int(e.id)],
                "statuses": [e.status]
            })
        else:
            n = len(found["ids"])
            found["lat"] = (
                found["lat"] * n + float(e.latitude)
            ) / (n + 1)
            found["lon"] = (
                found["lon"] * n + float(e.longitude)
            ) / (n + 1)

            found["ids"].append(int(e.id))
            found["statuses"].append(e.status)

    rows = []

    for g in groups:
        n = len(g["ids"])

        rows.append({
            "Damage type": CLASSES.get(g["class"], g["class"]),
            "Repeat observations": n,
            "RoadEcho index": min(100, n * 25),
            "Signal": "Repeat hotspot — inspect" if n > 1
                      else "Single observation",
            "Open events": sum(
                x in ["New", "Verified", "Reported"]
                for x in g["statuses"]
            ),
            "Latitude": g["lat"],
            "Longitude": g["lon"],
            "Event IDs": ", ".join(map(str, g["ids"]))
        })

    if not rows:
        return pd.DataFrame(columns=columns)

    return pd.DataFrame(rows, columns=columns).sort_values(
        "Repeat observations",
        ascending=False
    )


def load_yolo(file):
    if not file: return None
    from ultralytics import YOLO
    with tempfile.NamedTemporaryFile(delete=False,suffix=".pt") as f:
        f.write(file.getvalue()); path=f.name
    return YOLO(path)

def save_detection(cls,conf,source,path,bbox,lat,lon):
    with connect() as c:
        c.execute("""INSERT INTO events(detected_at,damage_class,confidence,
            source,image_path,bbox,latitude,longitude,status)
            VALUES(?,?,?,?,?,?,?,?,?)""",
            (datetime.now().isoformat(timespec="seconds"),cls,conf,source,path,
             json.dumps(bbox),lat,lon,"New"))

st.sidebar.title("🛣️ RoadVision AI")
page=st.sidebar.radio("Navigation",["Dashboard","Detect Image","Scan Video",
                                  "RoadEcho Hotspots","History & Repair","Reports"])
st.sidebar.caption("AI-assisted road inspection prototype")
st.title("RoadVision AI")
st.caption("Detect • Classify • Locate • Track • Report")

if page=="Dashboard":
    df=read_events()
    a,b,c=st.columns(3)
    a.metric("Total observations",len(df))
    b.metric("Awaiting review",int(df.status.isin(["New","Verified","Reported"]).sum()) if len(df) else 0)
    c.metric("Repaired",int((df.status=="Repaired").sum()) if len(df) else 0)
    st.subheader("Damage category summary")
    if len(df):
        labels=df.damage_class.map(lambda x:CLASSES.get(x,x))
        st.bar_chart(labels.value_counts())
        st.subheader("Latest observations")
        st.dataframe(df[["id","detected_at","damage_class","confidence","status"]].head(8),
                     use_container_width=True,hide_index=True)
    else: st.info("Upload a road image to begin.")
    st.subheader("RoadEcho Intelligence")
    st.write("RoadEcho groups same-class observations within 30 metres using supplied GPS coordinates. It highlights recurring locations for human inspection; it does not estimate physical road severity.")
    hot=road_echo(df)
    if len(hot): st.dataframe(hot,use_container_width=True,hide_index=True)
    else: st.info("Add GPS coordinates to detections to activate RoadEcho.")

elif page=="Detect Image":
    st.subheader("Upload and detect road damage")
    model_file=st.file_uploader("Upload your road-damage-trained YOLOv8 .pt model",type=["pt"])
    img_file=st.file_uploader("Choose road image",type=["jpg","jpeg","png"])
    threshold=st.slider("Confidence threshold",0.1,0.95,0.35,0.05)
    x,y=st.columns(2)
    lat=x.number_input("Latitude (0 if unavailable)",format="%.6f")
    lon=y.number_input("Longitude (0 if unavailable)",format="%.6f")
    if img_file:
        image=Image.open(img_file).convert("RGB")
        st.image(image,caption="Uploaded road image",use_container_width=True)
        if st.button("Run AI detection",type="primary"):
            if not model_file: st.error("Upload a trained .pt model first.")
            else:
                try:
                    model=load_yolo(model_file)
                    arr=np.array(image)
                    result=model.predict(arr,conf=threshold,verbose=False)[0]
                    annotated=cv2.cvtColor(result.plot(),cv2.COLOR_BGR2RGB)
                    st.image(annotated,caption="AI detection result",use_container_width=True)
                    det=[]
                    for box in result.boxes:
                        cid=int(box.cls.item())
                        name=str(result.names[cid]).upper()
                        aliases={"POTHOLE":"D40","LONGITUDINAL":"D00",
                                 "TRANSVERSE":"D10","ALLIGATOR":"D20"}
                        code=name if name in CLASSES else aliases.get(name,name)
                        det.append((code,float(box.conf.item()),
                                    [round(float(v),1) for v in box.xyxy[0].tolist()]))
                    st.session_state["detections"]=det
                    st.session_state["annotated"]=annotated
                    st.session_state["gps"]=(lat or None,lon or None)
                    st.success(f"Model returned {len(det)} detection(s).")
                    if det:
                        st.dataframe(pd.DataFrame([
                            {"Class":CLASSES.get(k,k),"Confidence":round(v,3),"Box":str(b)}
                            for k,v,b in det]),use_container_width=True,hide_index=True)
                except Exception as e: st.error(f"Model error: {e}")
    if st.button("Save detections to history",disabled=not bool(st.session_state.get("detections"))):
        arr=st.session_state["annotated"]
        name=f"evidence_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
        path=MEDIA/name; Image.fromarray(arr).save(path)
        lat,lon=st.session_state["gps"]
        for k,v,b in st.session_state["detections"]:
            save_detection(k,v,"Image",str(path),b,lat,lon)
        st.success("Saved. Review records in History & Repair.")

elif page=="Scan Video":
    st.subheader("Sampled-frame video scan")
    model_file=st.file_uploader("Upload road-damage-trained YOLOv8 .pt model",type=["pt"])
    video=st.file_uploader("Upload MP4/AVI video",type=["mp4","avi","mov"])
    every=st.slider("Analyze every Nth frame",5,60,15,5)
    if video and st.button("Scan video"):
        if not model_file: st.error("Upload a trained .pt model first.")
        else:
            with tempfile.NamedTemporaryFile(delete=False,suffix=".mp4") as f:
                f.write(video.getvalue()); vp=f.name
            try:
                model=load_yolo(model_file); cap=cv2.VideoCapture(vp)
                frame_no=0; saved=0; bar=st.progress(0)
                total=max(1,int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
                while True:
                    ok,frame=cap.read()
                    if not ok: break
                    if frame_no%every==0:
                        res=model.predict(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),verbose=False)[0]
                        if res.boxes is not None:
                            for box in res.boxes:
                                cid=int(box.cls.item()); raw=str(res.names[cid]).upper()
                                aliases={"POTHOLE":"D40","LONGITUDINAL":"D00","TRANSVERSE":"D10","ALLIGATOR":"D20"}
                                cls=raw if raw in CLASSES else aliases.get(raw,raw)
                                out=cv2.cvtColor(res.plot(),cv2.COLOR_BGR2RGB)
                                name=f"video_{datetime.now().strftime('%H%M%S_%f')}.jpg"
                                p=MEDIA/name; Image.fromarray(out).save(p)
                                save_detection(cls,float(box.conf.item()),"Video",str(p),
                                    [round(float(v),1) for v in box.xyxy[0].tolist()],None,None)
                                saved+=1
                    frame_no+=1; bar.progress(min(1,frame_no/total))
                cap.release(); st.success(f"Saved {saved} sampled-frame detections.")
            except Exception as e: st.error(str(e))

elif page=="RoadEcho Hotspots":
    st.subheader("RoadEcho — recurring road-defect locations")
    st.write("Same damage class + GPS points within 30 metres are grouped as one repeat hotspot. The index is a simple recurrence indicator, not an engineering severity score.")
    df=read_events(); hot=road_echo(df)
    if len(hot):
        st.dataframe(hot,use_container_width=True,hide_index=True)
        coords=hot.rename(columns={"Latitude":"lat","Longitude":"lon"})[["lat","lon"]]
        st.map(coords)
    else: st.info("No GPS-tagged observations available yet.")

elif page=="History & Repair":
    st.subheader("Inspection history and repair tracking")
    df=read_events()
    if not len(df): st.info("No saved detections yet.")
    else:
        st.dataframe(df[["id","detected_at","damage_class","confidence","source","status","latitude","longitude"]],
                     use_container_width=True,hide_index=True)
        eid=st.number_input("Event ID",min_value=1,step=1)
        status=st.selectbox("Update status",STATUSES)
        reviewer=st.text_input("Reviewer")
        if st.button("Update event"):
            with connect() as c:
                cur=c.execute("UPDATE events SET status=?,reviewer=? WHERE id=?",
                              (status,reviewer,int(eid)))
            if cur.rowcount: st.success("Event updated."); st.rerun()
            else: st.error("Event ID not found.")

elif page=="Reports":
    st.subheader("Export inspection records")
    df=read_events()
    if len(df):
        st.dataframe(df,use_container_width=True,hide_index=True)
        st.download_button("Download CSV",df.to_csv(index=False).encode(),
                           "roadvision_report.csv","text/csv")
        summary=df.groupby(["damage_class","status"]).size().reset_index(name="count")
        st.subheader("Summary by damage class and status")
        st.dataframe(summary,use_container_width=True,hide_index=True)
    else: st.info("No records to export.")

st.sidebar.divider()
st.sidebar.caption("Academic prototype • GPS is optional • Human verification required")
