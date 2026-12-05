"""Local geometry cues for small quantifiers, superscripts and numeric fractions."""
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from font_support import glyph_font


def quantifier(crop,hint,enhance):
    match=re.fullmatch(r'[V3=a∀∃]\s*([A-Za-z][A-Za-z,\s]*?)(?:\s+([E∈])\s+([A-Za-z]),?)?',hint.strip())
    if not match:return None
    if not all(re.fullmatch(r'[A-Za-z]',part.strip()) for part in match.group(1).strip().strip(',').split(',')):return None
    mask=np.uint8(enhance(crop)<165)*255
    _,_,stats,_=cv2.connectedComponentsWithStats(mask)
    choices=[v for v in stats[1:] if v[3]>8 and v[2]>4 and v[4]>12 and v[2]<v[3]*1.8]
    if not choices:return None
    x,y,w,h,_=min(choices,key=lambda v:v[0]);glyph=cv2.resize(mask[y:y+h,x:x+w],(32,40))>100
    font=glyph_font(80);scores=[]
    if font is None:return None
    for char in ['∀','∃','V','3','=']:
        im=Image.new('L',(150,150),0);ImageDraw.Draw(im).text((12,8),char,font=font,fill=255)
        a=np.array(im);xx,yy,ww,hh=cv2.boundingRect(cv2.findNonZero(np.uint8(a>100)))
        template=cv2.resize(a[yy:yy+hh,xx:xx+ww],(32,40))>100
        d=cv2.distanceTransform(np.uint8(~template),cv2.DIST_L2,3);e=cv2.distanceTransform(np.uint8(~glyph),cv2.DIST_L2,3)
        scores.append((float(d[glyph].mean()+e[template].mean()),char))
    score,char=min(scores)
    if char not in ['∀','∃'] or score>4:return None
    return (r'\forall ' if char=='∀' else r'\exists ')+match.group(1).strip().rstrip(',')+(r'\in '+match.group(3) if match.group(2) else '')


def superscripts(crop,enhance):
    _,_,stats,_=cv2.connectedComponentsWithStats(np.uint8(enhance(crop)<165))
    comps=[v for v in stats[1:] if v[2]>=3 and v[3]>=5 and v[4]>=9]
    if len(comps)<3:return 0
    normal=float(np.percentile([v[3] for v in comps],70))
    baseline=float(np.median([v[1]+v[3] for v in comps if v[3]>=normal*.8]))
    return min(3,sum(v[3]<normal*.7 and v[1]+v[3]<baseline-normal*.25 for v in comps))


def fraction_digits(crop,work,enhance):
    tesseract=shutil.which('tesseract')
    g=enhance(crop);ink=np.uint8(g<165)*255;h,w=g.shape
    bars=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((1,max(8,int(w*.08))),np.uint8))
    contours,_=cv2.findContours(bars,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);options=[]
    for contour in contours:
        x,y,bw,bh=cv2.boundingRect(contour)
        if not(h*.12<y<h*.82 and bh<max(7,h*.13) and bw>8):continue
        above=ink[max(0,y-int(h*.45)):max(0,y-1),max(0,x-2):min(w,x+bw+2)]
        below=ink[min(h,y+bh+1):min(h,y+int(h*.5)),max(0,x-2):min(w,x+bw+2)]
        if above.size and below.size and (above>0).sum()>8 and (below>0).sum()>8:options.append((bw,x,above,below))
    if not options:return None
    bw,x,above,below=max(options,key=lambda v:v[0])
    def digits(mask):
        points=cv2.findNonZero(mask)
        if points is None:return ''
        a,b,c,d=cv2.boundingRect(points);im=255-mask[b:b+d,a:a+c]
        im=cv2.resize(im,None,fx=5,fy=5,interpolation=cv2.INTER_CUBIC);im=cv2.copyMakeBorder(im,20,20,20,20,cv2.BORDER_CONSTANT,value=255)
        path=Path(work)/('digits_'+hashlib.sha256(im.tobytes()).hexdigest()[:12]+'.png');Image.fromarray(im).save(path)
        value=''
        if tesseract:
            result=subprocess.run([tesseract,str(path),'stdout','--psm','7','-l','eng','-c','tessedit_char_whitelist=0123456789'],capture_output=True,text=True,timeout=20, encoding='utf-8', errors='replace')
            value=re.sub(r'\D','',result.stdout)
        if value:return value
        # A crossed handwritten 7 is often rejected by Tesseract's digit whitelist.
        # This second local recognizer remains constrained to a numeric fraction cell.
        global _digit_model
        if '_digit_model' not in globals():
            from paddleocr import TextRecognition
            _digit_model=TextRecognition(model_name='PP-OCRv5_server_rec',
                model_dir=str(Path(__file__).resolve().parent/'models/PP-OCRv5_server_rec_infer'),
                device='cpu',enable_mkldnn=False,cpu_threads=4)
        prediction=list(_digit_model.predict(str(path)))[0].json['res']
        value=prediction['rec_text'].strip().translate(str.maketrans({'q':'9','O':'0','I':'1','l':'1'}))
        return value if re.fullmatch(r'\d+',value) and prediction['rec_score']>=.55 else ''
    numerator,denominator=digits(above),digits(below)
    if not numerator or not denominator:return None
    prefix=digits(ink[:,0:max(0,x-4)]) if x>bw*1.3 else ''
    return prefix,numerator,denominator


def leading_fraction(crop,work,enhance):
    """Locate the first equals sign, then read the fraction to its left."""
    ink=np.uint8(enhance(crop)<165)*255;h,w=ink.shape
    horizontal=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((1,max(8,int(h*.17))),np.uint8))
    contours,_=cv2.findContours(horizontal,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    bars=[cv2.boundingRect(c) for c in contours]
    equals=[]
    for x,y,bw,bh in bars:
        if bh>max(5,h*.13) or x<h*.6:continue
        for xx,yy,ww,hh in bars:
            if 3<yy-y<h*.3 and abs((x+bw/2)-(xx+ww/2))<max(4,bw*.3) and .6<bw/max(ww,1)<1.7:
                equals.append(min(x,xx))
    if not equals:return None
    left=crop[:,:max(1,min(equals)-2)]
    return fraction_digits(left,work,enhance)


def isolated_superscripts(rgb,ocr_lines):
    """Find small raised ink groups the line recognizer may have omitted."""
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);_,_,stats,_=cv2.connectedComponentsWithStats(np.uint8(gray<145))
    components=[v for v in stats[1:] if v[4]>=20 and v[2]>=4 and v[3]>=10]
    def box_area(b):return max(0,b[2]-b[0])*max(0,b[3]-b[1])
    def overlap(a,b):return box_area([max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])])
    result=[]
    typical=rgb.shape[1]/936
    for index,(x,y,w,h,pixels) in enumerate(components):
        if not(18*typical<h<65*typical and .35<w/h<1.5):continue
        upper=[(j,v) for j,v in enumerate(components) if x+w*.6<v[0]<x+w+h*.9 and y-h*.95<v[1]<y+h*.3
               and v[1]+v[3]<y+h*.8 and h*.3<v[3]<h*1.2 and .2<v[2]/v[3]<1.4]
        if not upper:continue
        box=[int(x),int(min(y,min(v[1] for _,v in upper))),int(max(x+w,max(v[0]+v[2] for _,v in upper))),int(y+h)]
        expanded=[box[0]-h*.35,box[1]-2,box[2]+h*.35,box[3]+4];used={index,*[j for j,_ in upper]}
        if any(overlap([v[0],v[1],v[0]+v[2],v[1]+v[3]],expanded)>box_area(box)*.12 for j,v in enumerate(components) if j not in used):continue
        coverage=max((overlap(l['bbox'],box)/max(1,box_area(box)) for l in ocr_lines),default=0)
        if coverage<.8:result.append((coverage,box))
    return [box for _,box in sorted(result)]


def superscript_loop_count(rgb,box):
    """Independent ink topology for ambiguous single-digit superscripts (e.g. 4/8)."""
    x1,y1,x2,y2=[int(v) for v in box];gray=cv2.cvtColor(rgb[y1:y2,x1:x2],cv2.COLOR_RGB2GRAY)
    ink=np.uint8(gray<145)*255;_,_,stats,_=cv2.connectedComponentsWithStats(ink)
    components=[v for v in stats[1:] if v[4]>=8 and v[3]>=5]
    if len(components)<2:return None
    bottom=max(v[1]+v[3] for v in components);height=float(np.median([v[3] for v in components]))
    upper=[v for v in components if v[1]+v[3]<bottom-height*.2]
    if len(upper)!=1:return None
    x,y,w,h,pixels=upper[0];glyph=ink[y:y+h,x:x+w]
    contours,hierarchy=cv2.findContours(glyph,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    return int(sum(hierarchy[0,i,3]>=0 and cv2.contourArea(c)>max(2,pixels*.04) for i,c in enumerate(contours))) if hierarchy is not None else 0
