import os, json, re, shutil, subprocess, tempfile, uuid, threading
from pathlib import Path
from functools import lru_cache
import requests
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv
load_dotenv()
ROOT=Path(__file__).resolve().parent
UP=ROOT/'SignBridge'; OUT=ROOT/'output'; OUT.mkdir(exist_ok=True)
app=FastAPI(title='Signbridge Studio')
lock=threading.Lock()
class Input(BaseModel):
    text:str
    mode:str='ai'
def dictionary():
    return {p.stem.upper():p for p in (UP/'Pose').glob('*.json')}
def resolve(tokens, signs):
    seq=[]; missing=[]
    for token in tokens:
        t=token.strip().upper()
        if t.startswith('FS:'):
            word=t[3:]
            if not re.fullmatch('[A-Z]+',word) or any(c not in signs for c in word): missing.append(t)
            else: seq.extend(word)
        elif t in signs: seq.append(t)
        else: missing.append(t)
    return seq,missing
SCHEMA={'type':'object','properties':{'gloss':{'type':'array','items':{'type':'string'}},'unresolved':{'type':'array','items':{'type':'string'}},'markers':{'type':'array','items':{'type':'string'}}},'required':['gloss','unresolved','markers'],'additionalProperties':False}
def translate(text,signs):
    prompt='Experimental English to ASL gloss. Preserve all meaning, negation and modality. Use context and ASL grammar, not English word order. Choose lexical signs from the provided exact IDs. Paraphrase with available signs when faithful. For proper names or appropriate unknown terms use FS:NAME only, not individual letters. Do not invent IDs. Report all unexpressed meaning in unresolved and needed facial/body grammar in markers. Output JSON only.'
    payload=json.dumps({'english':text,'sign_ids':sorted(signs)})
    if os.getenv('AI_PROVIDER','ollama')=='openai':
        from openai import OpenAI
        model=os.environ['OPENAI_MODEL']
        r=OpenAI().responses.create(model=model,reasoning={'effort':'low'},instructions=prompt,input=payload,text={'format':{'type':'json_schema','name':'asl','schema':SCHEMA,'strict':True}})
        result=json.loads(r.output_text)
    else:
        r=requests.post('http://127.0.0.1:11434/api/chat',json={'model':os.getenv('OLLAMA_MODEL','qwen2.5:3b'),'messages':[{'role':'system','content':prompt},{'role':'user','content':payload}],'format':SCHEMA,'stream':False,'options':{'temperature':0,'num_ctx':8192}},timeout=300)
        r.raise_for_status(); result=json.loads(r.json()['message']['content'])
    for key in SCHEMA['required']:
        if not isinstance(result.get(key),list) or not all(isinstance(x,str) for x in result[key]): raise ValueError('Invalid AI response')
    return result

def render(seq, signs):
    import sys, cv2, numpy as np
    sys.path.insert(0,str(UP)) if str(UP) not in sys.path else None
    from animation_lib import AnimationDirector
    if not shutil.which('ffmpeg'): raise RuntimeError('FFmpeg is not on PATH')
    name=uuid.uuid4().hex; target=OUT/f'{name}.mp4'
    director=AnimationDirector(str(UP/'Pose')); renderer=director.renderer
    segments=[]
    for sign in seq:
        matrix,joints=director.loader.load_sequence(str(signs[sign]))
        if matrix is None or len(matrix)==0: raise ValueError(f'Invalid motion: {sign}')
        if not np.isfinite(matrix).any(): raise ValueError(f'Empty motion: {sign}')
        segments.append((matrix,joints,sign))
    with tempfile.TemporaryDirectory() as tmp:
        raw=Path(tmp)/'raw.mp4'
        writer=cv2.VideoWriter(str(raw),cv2.VideoWriter_fourcc(*'mp4v'),director.loader.target_fps,(renderer.w,renderer.h))
        if not writer.isOpened(): raise RuntimeError('Cannot open video encoder')
        renderer.head_radius = 52
        renderer.C_BG = (255, 255, 255)
        scale = np.array([renderer.w, renderer.h], dtype=float) * 1.3
        asset = cv2.imread(str(UP / 'avatar10_head.png'), cv2.IMREAD_UNCHANGED)
        if asset is None:
            raise RuntimeError('Missing avatar10_head.png')
        aw = int(renderer.head_radius * 2.75)
        ah = round(asset.shape[0] * aw / asset.shape[1])
        head_before = np.array([round(aw * .50), round(ah * .35)]) + 4
        head_after = np.array([aw - round(aw * .50), ah - round(ah * .35)]) + 4
        clouds = []
        noses = []
        for matrix, joints, sign in segments:
            ids = [i for i, j in enumerate(joints) if not j.endswith(('_knee', '_ankle'))]
            clouds.append(matrix[:, ids, :].reshape(-1, 2))
            if 'nose' in joints:
                noses.append(matrix[:, joints.index('nose'), :])
        points = np.concatenate(clouds)
        points = points[np.isfinite(points).all(axis=1)] * scale
        if len(points) == 0:
            raise ValueError('No usable motion coordinates')
        nose_points = np.concatenate(noses) if noses else np.empty((0, 2))
        nose_points = nose_points[np.isfinite(nose_points).all(axis=1)] * scale
        lo, hi = points.min(axis=0), points.max(axis=0)
        if len(nose_points):
            nlo, nhi = nose_points.min(axis=0), nose_points.max(axis=0)

        def bounds(z):
            lower, upper = lo * z - 20, hi * z + 20
            if len(nose_points):
                lower = np.minimum(lower, nlo * z - head_before)
                upper = np.maximum(upper, nhi * z + head_after)
            return lower, upper

        safe_lo = np.array([18, 50])
        safe_hi = np.array([renderer.w - 18, renderer.h - 68])
        a, b = 0.0, 1.25
        for _ in range(25):
            mid = (a + b) / 2
            lower, upper = bounds(mid)
            if np.all(upper - lower <= safe_hi - safe_lo):
                a = mid
            else:
                b = mid
        zoom = a
        lower, upper = bounds(zoom)
        shift = (safe_lo + safe_hi - lower - upper) / 2 - np.array([renderer.w // 2, renderer.h // 2])

        def draw(frame, joints, label):
            adjusted = (frame * scale * zoom + shift) / scale
            img = renderer.create_canvas()
            renderer.draw_frame(img, dict(zip(joints, adjusted)), '')
            if label:
                cv2.putText(img, str(label), (20, 34), cv2.FONT_HERSHEY_SIMPLEX, .7, (45, 45, 45), 2, cv2.LINE_AA)
            writer.write(img)

        try:
            last=None
            for matrix,joints,sign in segments:
                if last is not None:
                    for frame in director._create_transition(last,matrix[0],director.transition_frames): draw(frame,joints,'')
                for frame in matrix: draw(frame,joints,sign)
                last=matrix[-1]
        finally: writer.release()
        subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(raw),'-c:v','libx264','-preset','ultrafast','-pix_fmt','yuv420p','-movflags','+faststart',str(target)],check=True)
    return '/output/'+target.name
@app.get('/api/status')
def status():
    signs=dictionary(); return {'count':len(signs),'ffmpeg':bool(shutil.which('ffmpeg')),'examples':[x for x in ['HELLO','THANK-YOU','THANK YOU','HELP','APPLE','SCHOOL','EAT','WATER','PIZZA'] if x in signs]}
@app.post('/api/translate')
def run(data:Input):
    text=data.text.strip(); signs=dictionary()
    if not text or len(text)>500: raise HTTPException(400,'Enter 1–500 characters.')
    if not signs: raise HTTPException(503,'Missing SignBridge/Pose. Run setup first.')
    try:
        if data.mode=='gloss': result={'gloss':[x.strip() for x in text.split(',') if x.strip()],'unresolved':[],'markers':[]}
        elif data.mode=='ai': result=translate(text,signs)
        else: raise ValueError('Unknown mode')
        seq,missing=resolve(result['gloss'],signs); unresolved=result['unresolved']+missing
        if unresolved or not seq: return {**result,'unresolved':unresolved or ['No signs returned'],'video':None}
        if len(seq)>80: raise ValueError('Too many signs. Use a shorter sentence.')
        with lock: video=render(seq,signs)
        return {**result,'video':video,'sequence':seq}
    except Exception as e: raise HTTPException(500,str(e))
@lru_cache(maxsize=1)
def speech_model():
    from faster_whisper import WhisperModel
    return WhisperModel('base.en',device='cpu',compute_type='int8')
@app.post('/api/transcribe')
def transcribe(audio:UploadFile=File(...)):
    data=audio.file.read(15_000_001)
    if not data or len(data)>15_000_000: raise HTTPException(400,'Audio must be under 15 MB.')
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'recording'; path.write_bytes(data)
            with lock:
                segments,_=speech_model().transcribe(str(path),language='en',vad_filter=True)
                text=' '.join(s.text.strip() for s in segments)
        return {'text':text}
    except Exception as e: raise HTTPException(500,str(e))
app.mount('/output',StaticFiles(directory=OUT),name='output')
app.mount('/',StaticFiles(directory=ROOT/'static',html=True),name='web')
