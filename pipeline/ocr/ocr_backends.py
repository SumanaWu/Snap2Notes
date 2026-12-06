"""OCR adapters sharing UTF-8 text, pixel boxes and real word-level coordinates."""
from __future__ import annotations
import csv
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def normalize_paddle_result(value):
    value=value.get('res',value);texts=value.get('rec_texts',[]);scores=value.get('rec_scores',[])
    boxes=value.get('rec_boxes',[]);polys=value.get('rec_polys',[])
    word_texts=value.get('text_word',[]);word_boxes=value.get('text_word_boxes',[])
    lines=[]
    for index,text in enumerate(texts):
        if not text.strip():continue
        if len(boxes)>index:box=[float(v) for v in boxes[index]]
        else:
            polygon=polys[index];box=[min(float(p[0]) for p in polygon),min(float(p[1]) for p in polygon),
                                     max(float(p[0]) for p in polygon),max(float(p[1]) for p in polygon)]
        words=[]
        if index<len(word_texts) and index<len(word_boxes):
            if len(word_texts[index])!=len(word_boxes[index]):raise ValueError('Paddle word text/box count mismatch')
            tokens=list(zip(word_texts[index],word_boxes[index]));group=[]
            has_spaces=any(any(c.isspace() for c in word) for word,_ in tokens)
            def flush():
                if not group:return
                words.append({'text':''.join(word for word,_ in group),
                    'bbox':[min(float(b[0]) for _,b in group),min(float(b[1]) for _,b in group),
                            max(float(b[2]) for _,b in group),max(float(b[3]) for _,b in group)]})
                group.clear()
            for word,bounds in tokens:
                if word.isspace():flush();continue
                if not word.strip():continue
                if word[0].isspace():flush()
                group.append((word.strip(),bounds))
                if word[-1].isspace():flush()
                if not has_spaces and any(c.isspace() for c in text):flush()
            flush()
        lines.append({'text':text,'bbox':box,'confidence':float(scores[index]),'words':words,'ocr_backend':'paddle'})
    return lines


def merge_paddle_views(enhanced,color):
    """Recover missed lines from original pixels using the same OCR model.

    Scores are compared only within Paddle. Two image views are not treated as
    independent model votes. A matched replacement retains its own word boxes.
    """
    def overlap(a,b):
        intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
        area=lambda box:max(1,(box[2]-box[0])*(box[3]-box[1]))
        return intersection/(area(a)+area(b)-intersection),intersection/min(area(a),area(b))
    output=list(enhanced)
    for line in color:
        matches=[(index,*overlap(line['bbox'],other['bbox'])) for index,other in enumerate(output)]
        best=max(matches,key=lambda v:v[1],default=None)
        if best and best[1]>=.55:
            if line['confidence']>output[best[0]]['confidence']:output[best[0]]=line
        elif not any(part>=.45 for _,_,part in matches):output.append(line)
    return sorted(output,key=lambda line:(line['bbox'][1],line['bbox'][0]))


def cpu_threads():
    """Paddle CPU threads: the performance cores (up to 8), not a fixed 4."""
    import os
    return max(1,min(8,(os.cpu_count() or 4)-2))


class PaddleOCRBackend:
    name='paddle'
    def __init__(self,det_dir=None,rec_dir=None,device='cpu'):
        det=Path(det_dir or ROOT/'models/PP-OCRv5_server_det_infer')
        rec=Path(rec_dir or ROOT/'models/PP-OCRv5_server_rec_infer')
        if not det.is_dir() or not rec.is_dir():raise RuntimeError('OCR model missing. Run python download_model.py')
        from paddleocr import PaddleOCR
        # The model name must match the weights (server or mobile); it is read from the folder name.
        name=lambda folder,default:next((n for n in ('PP-OCRv5_server_det','PP-OCRv5_mobile_det','PP-OCRv5_server_rec','PP-OCRv5_mobile_rec')
                                         if folder.name.startswith(n)),default)
        self.model=PaddleOCR(text_detection_model_name=name(det,'PP-OCRv5_server_det'),text_detection_model_dir=str(det),
            text_recognition_model_name=name(rec,'PP-OCRv5_server_rec'),text_recognition_model_dir=str(rec),
            use_doc_orientation_classify=False,use_doc_unwarping=False,use_textline_orientation=False,
            return_word_box=True,device=device,enable_mkldnn=False,cpu_threads=cpu_threads())
    def recognize(self,path):
        return normalize_paddle_result(list(self.model.predict(str(path),return_word_box=True))[0].json)


class VisionOCRBackend:
    name='vision'
    def __init__(self,binary=None):
        self.binary=Path(binary or ROOT/'bin/vision_ocr')
        if sys.platform!='darwin':raise RuntimeError('Apple Vision is available only on macOS. Use --ocr paddle on Windows/Linux.')
        if not self.binary.is_file():raise RuntimeError('Build the optional macOS adapter with sh build_native.sh, or use --ocr paddle.')
    def recognize(self,path):
        result=subprocess.run([str(self.binary),str(path)],capture_output=True,text=True,encoding='utf-8',check=True,timeout=120)
        return json.loads(result.stdout)


class TesseractOCRBackend:
    name='tesseract'
    def __init__(self,language='eng'):
        self.binary=shutil.which('tesseract');self.language=language
        if not self.binary:raise RuntimeError('Tesseract not found. Install it or use --ocr paddle.')
    def recognize(self,path):
        result=subprocess.run([self.binary,str(path),'stdout','--psm','11','-l',self.language,'tsv'],
            capture_output=True,text=True,encoding='utf-8',check=True,timeout=120)
        groups={}
        for row in csv.DictReader(io.StringIO(result.stdout),delimiter='\t'):
            if row['level']!='5' or not row['text'].strip() or float(row['conf'])<0:continue
            x,y,w,h=(int(row[k]) for k in ['left','top','width','height'])
            key=tuple(row[k] for k in ['block_num','par_num','line_num'])
            groups.setdefault(key,[]).append({'text':row['text'],'bbox':[x,y,x+w,y+h],'confidence':float(row['conf'])/100})
        return [{'text':' '.join(w['text'] for w in group),'words':group,
                 'bbox':[min(w['bbox'][0] for w in group),min(w['bbox'][1] for w in group),
                         max(w['bbox'][2] for w in group),max(w['bbox'][3] for w in group)],
                 'confidence':sum(w['confidence'] for w in group)/len(group),'ocr_backend':'tesseract'} for group in groups.values()]


def select_ocr_engine(engine='auto',det_dir=None,vision_bin=None):
    if engine=='auto':
        det=Path(det_dir or ROOT/'models/PP-OCRv5_server_det_infer')
        native=Path(vision_bin or ROOT/'bin/vision_ocr')
        engine='paddle' if det.is_dir() else ('vision' if sys.platform=='darwin' and native.is_file() else 'tesseract')
    return engine


def create_ocr(engine='auto',det_dir=None,rec_dir=None,vision_bin=None,device='cpu'):
    engine=select_ocr_engine(engine,det_dir,vision_bin)
    if engine=='paddle':return PaddleOCRBackend(det_dir,rec_dir,device)
    if engine=='vision':return VisionOCRBackend(vision_bin)
    if engine=='tesseract':return TesseractOCRBackend()
    raise ValueError('Unsupported OCR engine: '+engine)
