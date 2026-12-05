#!/usr/bin/env python3
"""Automatic, content-only transcription: native LaTeX mathematics, text, tables and real figures."""
from __future__ import annotations
import argparse
import ast
from fractions import Fraction
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import unicodedata
import sys
import cv2
import numpy as np
from PIL import Image
from pipeline import area, intersection, clip_box, enhance_for_ocr, join_inline_fragments
from math_geometry import quantifier, superscripts, fraction_digits, leading_fraction
from font_support import latex_font_setup

ROOT=Path(__file__).resolve().parent
MATH_MAP={'≤':r'\leq ','≥':r'\geq ','≠':r'\neq ','∈':r'\in ','∉':r'\notin ',
          '∀':r'\forall ','∃':r'\exists ','¬':r'\neg ','∑':r'\sum ','∫':r'\int ',
          '→':r'\to ','⇒':r'\Rightarrow ','×':r'\times ','÷':r'\div ','Σ':r'\Sigma ',
          'Γ':r'\Gamma ','δ':r'\delta ','α':r'\alpha ','β':r'\beta ','θ':r'\theta ',
          '∧':r'\land ','∨':r'\lor ','⊂':r'\subset ','∞':r'\infty '}
MATH_HOMOGLYPHS=str.maketrans({'А':'A','В':'B','С':'C','Е':'E','Н':'H','К':'K','М':'M','О':'O','Р':'P','Т':'T','Х':'X',
                             'а':'a','с':'c','е':'e','о':'o','р':'p','х':'x','у':'y','і':'i','Г':'Γ'})


def text_tex(s):
    parts=[]
    for c in str(s):
        if c in MATH_MAP:parts.append(r'\('+MATH_MAP[c].strip()+r'\)')
        else:parts.append({'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$',
                           '#':r'\#','_':r'\_','{':r'\{','}':r'\}','^':r'\textasciicircum{}',
                           '~':r'\textasciitilde{}','•':r'\textbullet{}'}.get(c,c))
    return ''.join(parts)


def math_text(s):
    s=str(s).strip().translate(MATH_HOMOGLYPHS).replace('−','-').replace('–','-').replace('—','-')
    supers={'⁰':'0','¹':'1','²':'2','³':'3','⁴':'4','⁵':'5','⁶':'6','⁷':'7','⁸':'8','⁹':'9','ⁿ':'n'}
    s=re.sub('['+''.join(supers)+']+',lambda m:'^{'+''.join(supers[c] for c in m.group())+'}',s)
    s=unicodedata.normalize('NFKC',s)
    for c,v in MATH_MAP.items():s=s.replace(c,v)
    for word,command in [('implies',r'\Rightarrow'),('iff',r'\Leftrightarrow'),('xor',r'\oplus'),
                         ('and',r'\land'),('not',r'\neg'),('or',r'\lor')]:
        s=re.sub(r'\b'+word+r'\b',lambda _:command+' ',s,flags=re.I)
    s=s.replace('>=',r'\geq ').replace('<=',r'\leq ').replace('!=',r'\neq ').replace('*',r'\cdot ')
    s=re.sub(r'(?<![A-Za-z0-9])(-?\d+)\s*/\s*(\d+)(?![A-Za-z0-9])',lambda m:r'\frac{'+m.group(1)+'}{'+m.group(2)+'}',s)
    s=re.sub(r'\^\s*([A-Za-z0-9]+)',r'^{\1}',s)
    s=s.replace('%',r'\%').replace('％',r'\%').replace('€',r'\in ')
    s=re.sub(r'(?<!\\)\b(sin|cos|tan|log|ln|lim)\b',lambda m:'\\'+m.group(),s)
    s=re.sub(r'(?<!\\)\b([a-zA-Z]{4,})\b',lambda m:m.group() if set(m.group().lower())<=set('uvwxyznpk') else r'\text{'+m.group()+'}',s)
    return s


def ascii_math(s):
    if not re.search(r'[=^+*/<>≥≤]',s):return False
    words=re.findall(r'[A-Za-z]+',s)
    return all(len(w)<=3 or set(w.lower())<=set('uvwxyznpk') or w.casefold() in {'implies','and','not','xor','iff','or'} for w in words) and not re.search(r'\\|\$|%.*[A-Za-z]{4}',s)


def clean_math(s):
    s=s.strip().strip('$').strip().translate(MATH_HOMOGLYPHS)
    for char,command in MATH_MAP.items():s=s.replace(char,command)
    for a,b in [(r'\[',''),(r'\]',''),(r'\(',' '),(r'\)',' '),
                (r'\begin{align*}',r'\begin{aligned}'),(r'\end{align*}',r'\end{aligned}'),
                (r'\begin{align}',r'\begin{aligned}'),(r'\end{align}',r'\end{aligned}')]:s=s.replace(a,b)
    s=re.sub(r'\\(?:label|tag)\{[^{}]*\}','',s)
    s=re.sub(r'\\(?:hspace|vspace)\*?\{[^{}]*\}',' ',s)
    s=s.replace('>=',r'\geq ').replace('<=',r'\leq ')
    s=re.sub(r'(?<!\\)%',r'\%',s)
    depth=0;balanced=True
    for token in re.finditer(r'\\(left|right)(?![A-Za-z])',s):
        depth+=1 if token.group(1)=='left' else -1
        if depth<0:balanced=False
    if depth or not balanced:s=re.sub(r'\\(?:left|right|middle)(?![A-Za-z])\s*', '',s)
    if not re.search(r'\\begin\{(?:aligned|array|cases|[pbvBV]?matrix)',s):s=s.replace('&',r'\;')
    s=s.replace(r'\degree',r'^{\circ}')
    s=re.sub(r'\\(Gamma|Sigma|Delta|Theta|Omega|alpha|beta|gamma|delta)(?:arrow|rightarrow)',lambda m:'\\'+m.group(1)+r'\to ',s)
    s=re.sub(r'\\textcircled\{([^{}]*)\}',lambda m:r'\text{\textcircled{'+m.group(1)+'}}',s)
    if not re.search(r'\\(?:text|mathrm|operatorname)\s*\{',s):
        s=re.sub(r'(?<![\\A-Za-z{])([A-Za-z]{4,}(?:-[A-Za-z]+)*)(?![A-Za-z])',
                 lambda m:r'\text{'+m.group(1)+'}' if m.group(1).casefold() not in {'limsup','liminf'} and not set(m.group(1).lower())<=set('uvwxyznpk') else m.group(1),s)
    return s


def math_risk(s):
    if not s or len(s)>1400:return 100
    if re.search(r'\\(?:input|include|write|openout|read|def|catcode|usepackage|includegraphics|special|csname)\b',s):return 100
    depth=0
    for c in re.sub(r'\\[{}]','',s):
        depth+=(c=='{')-(c=='}')
        if depth<0:return 100
    if depth:return 100
    if s.count(r'\begin')!=s.count(r'\end'):return 100
    if re.search(r'(.{2,60})\1{5,}',s):return 100
    if re.search(r'[\u4e00-\u9fff]',s):return 40
    if len(re.findall(r'\\(?:text|mathrm|mathsf)\{',s))>25:return 100
    return max(0,len(s)-600)/100


def numeric_percent_candidate(s):
    """Constrain x/% confusion only within numeric percentage calculations."""
    if re.search(r'[A-Za-z]',re.sub(r'\\[A-Za-z]+','',s).replace('x','')):return s
    s=re.sub(r'(?<=[0-9}])\s*x\s*(?=,|;|:|\+|-|=|$|\\(?:cdot|div))',lambda _:r'\%',s)
    s=re.sub(r'(?<=[0-9}])\s*\\times\s*(?=,|;|=|$|\\frac)',lambda _:r'\%',s)
    s=re.sub(r'(\\%)\s*\\(?:cdot|div)\s*(?=\\frac)',r'\1,',s)
    s=re.sub(r'(\\%)\s*(?:[:+\-]|(?=\\frac))\s*(?=\\frac)',r'\1,',s)
    return s


def numeric_identity_loss(s):
    """Compare model candidates using exact arithmetic; never invent a replacement value."""
    def expression(value):
        def expand(text):
            out='';i=0
            def group(pos):
                if pos>=len(text) or text[pos]!='{':raise ValueError()
                start=pos+1;depth=1;pos+=1
                while pos<len(text) and depth:
                    depth+=(text[pos]=='{')-(text[pos]=='}');pos+=1
                if depth:raise ValueError()
                return text[start:pos-1],pos
            while i<len(text):
                if text.startswith(r'\frac',i):
                    a,i=group(i+5);b,i=group(i);fraction='('+expand(a)+'/'+expand(b)+')'
                    mixed=re.search(r'\d+(?:\.\d+)?\s*$',out)
                    if mixed:out=out[:mixed.start()]+'('+mixed.group().strip()+'+'+fraction+')'
                    else:out+=fraction
                else:out+=text[i];i+=1
            return out
        value=expand(value).replace(r'\%', '/100').replace(r'\times','*').replace(r'\cdot','*').replace(r'\div','/')
        value=value.replace('{','(').replace('}',')').strip().rstrip('.')
        def calculate(node):
            if isinstance(node,ast.Constant) and type(node.value) in (int,float):return Fraction(str(node.value))
            if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):return -calculate(node.operand)
            if isinstance(node,ast.BinOp):
                a,b=calculate(node.left),calculate(node.right)
                if isinstance(node.op,ast.Add):return a+b
                if isinstance(node.op,ast.Sub):return a-b
                if isinstance(node.op,ast.Mult):return a*b
                if isinstance(node.op,ast.Div):return a/b
            raise ValueError()
        return calculate(ast.parse(value,mode='eval').body)
    losses=[]
    try:
        for part in re.split('[,;]',s):
            if '=' not in part:continue
            values=[expression(v) for v in part.split('=')]
            losses.extend(min(10,float(abs(a-b))*10) for a,b in zip(values,values[1:]))
    except (ValueError,SyntaxError,ZeroDivisionError,RecursionError):return None
    return sum(losses) if losses else None


def merge_rows(lines,tolerance=0.5):
    groups=[]
    for line in sorted(lines,key=lambda l:(l['bbox'][1]+l['bbox'][3])/2):
        y=(line['bbox'][1]+line['bbox'][3])/2;h=line['bbox'][3]-line['bbox'][1]
        if groups and abs(y-groups[-1]['y'])<max(9,h*tolerance):
            groups[-1]['items'].append(line);groups[-1]['y']=float(np.mean([(x['bbox'][1]+x['bbox'][3])/2 for x in groups[-1]['items']]))
        else:groups.append({'y':y,'items':[line]})
    return [sorted(g['items'],key=lambda l:l['bbox'][0]) for g in groups]


class FormulaReader:
    def __init__(self,work,primary='PP-FormulaNet_plus-M',secondary='PP-FormulaNet-S'):
        self.work=Path(work);self.work.mkdir(parents=True,exist_ok=True)
        self.primary=primary;self.secondary=secondary;self.models={};self.records=[]
        self.cache_path=self.work/'formula_cache.json'
        self.cache=json.loads(self.cache_path.read_text(encoding='utf-8')) if self.cache_path.exists() else {}

    def model(self,name):
        if name not in self.models:
            from paddleocr import FormulaRecognition
            self.models[name]=FormulaRecognition(model_name=name,model_dir=str(ROOT/'models'/(name+'_infer')),
                device='cpu',enable_mkldnn=False,cpu_threads=4)
        return self.models[name]

    def infer(self,rgb,name,mode):
        gray=enhance_for_ocr(rgb)
        low,high=np.percentile(gray,[1,85])
        if high-low>15:gray=np.clip((gray.astype(float)-low)*255/(high-low),0,255).astype('uint8')
        if mode=='binary':gray=cv2.threshold(gray,170,255,cv2.THRESH_BINARY)[1]
        ink=cv2.findNonZero((gray<175).astype('uint8'))
        if ink is not None:
            x,y,w,h=cv2.boundingRect(ink);gray=gray[max(0,y-2):y+h+2,max(0,x-2):x+w+2]
        gray=cv2.copyMakeBorder(gray,8,8,8,8,cv2.BORDER_CONSTANT,value=255)
        key=hashlib.sha256(gray.tobytes()+name.encode()+mode.encode()).hexdigest()
        if key not in self.cache:
            result=list(self.model(name).predict(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR),batch_size=1))[0]
            self.cache[key]=result.json['res']['rec_formula'];self.cache_path.write_text(json.dumps(self.cache,ensure_ascii=False), encoding='utf-8')
        return clean_math(self.cache[key])

    def read(self,rgb,box,hint='',force=False,identifier='',numeric_target=None):
        h,w=rgb.shape[:2];box=clip_box(box,w,h);x1,y1,x2,y2=box
        hint=hint.strip()
        native_crop=rgb[y1:y2,x1:x2]
        quant_pad=max(7,int((y2-y1)*.72)) if re.match(r'^[V3=∀∃]\s*[A-Za-z]',hint) else 7
        quant=quantifier(rgb[max(0,y1-7):min(h,y2+7),max(0,x1-7):min(w,x2+7)],hint,enhance_for_ocr)
        if quant is None and quant_pad>7:
            quant=quantifier(rgb[max(0,y1-7):min(h,y2+7),max(0,x1-quant_pad):min(w,x2+7)],hint,enhance_for_ocr)
        ambiguous_native=bool(re.search(r'^=\s*[A-Za-z]$|=\s*\d+[A-Za-z]|\d+\.\s*[V3][A-Za-z]|[A-Za-z]\s+E\s+[A-Za-z]|eL\b',hint))
        if quant:
            chosen=quant;candidates=[{'engine':'quantifier_glyph_geometry','latex':chosen}]
        elif hint and (re.search(r'\b(?:implies|iff|xor)\b',hint,re.I) or (ascii_math(hint) and ('^' in hint or (not ambiguous_native and hint.count('|')%2==0 and '/' not in hint and '%' not in hint and 'n1' not in hint and y2-y1<65)))):
            chosen=math_text(hint);candidates=[{'engine':'structured_ocr','latex':chosen}]
        else:
            padding=max(7,int((y2-y1)*.12))
            crop=rgb[max(0,y1-padding):min(h,y2+padding),max(0,x1-padding):min(w,x2+padding)]
            candidates=[{'engine':self.primary,'latex':self.infer(crop,self.primary,'gray')}]
            candidates.append({'engine':self.primary+'_binary','latex':self.infer(crop,self.primary,'binary')})
            expected_supers=superscripts(native_crop,enhance_for_ocr)
            if all(math_risk(c['latex'])>=100 for c in candidates):
                candidates.append({'engine':self.secondary,'latex':self.infer(crop,self.secondary,'gray')})
            elif expected_supers and all(c['latex'].count('^')<expected_supers for c in candidates):
                candidates.append({'engine':self.secondary,'latex':self.infer(crop,self.secondary,'gray')})
            if force:
                numeric=fraction_digits(native_crop,self.work,enhance_for_ocr)
                if numeric:
                    prefix,num,den=numeric
                    if any((r'\frac{'+num+'}') in c['latex'] or ('}{'+den+'}') in c['latex'] for c in candidates):
                        candidates.append({'engine':'fraction_bar_digit_ensemble','latex':prefix+r'\frac{'+num+'}{'+den+'}'+(r'\%' if '%' in hint else '')})
            if hint and ascii_math(hint):candidates.append({'engine':'structured_ocr','latex':math_text(hint)})
            percent_context='%' in hint or getattr(self,'percentage_context',False)
            if force and ('%' in hint or numeric_target):
                for candidate in candidates:
                    value=candidate['latex'].lstrip('= ').replace(r'\gamma',r'\%')
                    value=re.sub(r'\\(?:times|cdot)\s*$',lambda _:r'\%',value)
                    candidate['latex']=value if value.endswith(r'\%') else value+r'\%'
            if percent_context and not force:
                for candidate in candidates:candidate['latex']=numeric_percent_candidate(candidate['latex'])
                numeric=leading_fraction(native_crop,self.work,enhance_for_ocr)
                if numeric and not numeric[0]:
                    _,num,den=numeric;replacement=r'\frac{'+num+'}{'+den+'}'
                    if any('}{'+den+'}' in c['latex'] for c in candidates):
                        variants=[]
                        for c in candidates:
                            match=re.match(r'(?:1\s*)?\\frac\{',c['latex'])
                            if not match:continue
                            depth=0;groups=0;end=None
                            for index in range(match.end()-1,len(c['latex'])):
                                char=c['latex'][index];depth+=(char=='{')-(char=='}')
                                if char=='}' and depth==0:
                                    groups+=1
                                    if groups==2:end=index+1;break
                            if end:
                                revised=replacement+c['latex'][end:]
                                if revised!=c['latex']:variants.append({'engine':c['engine']+'_leading_digit_ensemble','latex':revised})
                        candidates.extend(variants)
            def score(c):
                score=math_risk(c['latex'])
                if c['engine']=='structured_ocr':score+=.4
                if c['engine']=='fraction_bar_digit_ensemble':score-=1
                if expected_supers and r'\frac' not in c['latex']:score+=abs(c['latex'].count('^')-expected_supers)*1.2
                # Prefer a clear, corroborated exponent over a model's division sign.
                if '^' in hint and r'\div' in c['latex']:score+=5
                if force and re.search(r'\\frac\{[^{}]*\\frac',c['latex']):score+=4
                if numeric_target:
                    loss=numeric_identity_loss(c['latex']+'='+numeric_target)
                    score+=loss*10 if loss is not None else 20
                if percent_context and not force:
                    loss=numeric_identity_loss(c['latex'])
                    if loss is not None:score+=loss
                    elif '=' in c['latex']:score+=10
                    expected_percent=min(3,max(hint.count('%'),2 if getattr(self,'percentage_context',False) else 0))
                    score+=max(0,expected_percent-c['latex'].count(r'\%'))*4
                if hint.startswith('(') and hint.rstrip(',').endswith(')') and c['latex'].startswith('|'):score+=2
                return score
            chosen=min(candidates,key=score)['latex']
            if percent_context and not force:
                # Align comma-separated numerical equality chains. Every term in
                # this variant already came from a recognizer or corroborated digits.
                base_parts=chosen.split(',');parts=[]
                for index,part in enumerate(base_parts):
                    terms=part.split('=');options=[[term] for term in terms]
                    if len(terms)>1:
                        for candidate in candidates:
                            peer=candidate['latex'].split(',')
                            if len(peer)<len(base_parts):continue
                            peer_terms=peer[index].split('=')
                            if len(peer_terms)!=len(terms):continue
                            for pos,term in enumerate(peer_terms):
                                if term not in options[pos]:options[pos].append(term)
                        best=part;loss=numeric_identity_loss(part)
                        for combination in itertools.islice(itertools.product(*options),256):
                            value='='.join(combination);candidate_loss=numeric_identity_loss(value)
                            if candidate_loss is not None and (loss is None or candidate_loss<loss):best,loss=value,candidate_loss
                        part=best
                    parts.append(part)
                hybrid=','.join(parts)
                if hybrid!=chosen:
                    candidates.append({'engine':'numeric_chain_ensemble','latex':hybrid});chosen=hybrid
            if force and '%' in hint:
                chosen=chosen.lstrip('= ').replace(r'\gamma',r'\%')
                chosen=re.sub(r'\\(?:times|cdot)\s*$',lambda _:r'\%',chosen)
                if not chosen.endswith(r'\%'):chosen+=r'\%'
            if math_risk(chosen)>=100:chosen=math_text(hint) if hint else r'\text{}'
        chosen=clean_math(chosen)
        if math_risk(chosen)>=100:chosen=r'\text{'+text_tex(hint)+'}'
        self.records.append({'id':identifier,'bbox':box,'hint':hint,'latex':chosen,'candidates':candidates})
        return chosen


class ContentBuilder:
    def __init__(self,source,out,work):
        self.source=Path(source).resolve();self.out=Path(out).resolve();self.work=Path(work).resolve()
        self.out.mkdir(parents=True,exist_ok=True);(self.out/'figures').mkdir(exist_ok=True)
        self.work.mkdir(parents=True,exist_ok=True)
        os.environ.setdefault('PADDLE_PDX_CACHE_HOME',str(self.work/'cache'))
        os.environ.setdefault('MPLCONFIGDIR',str(self.work/'mpl'))
        os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK','True')
        self.doc=json.loads((self.source/'document.json').read_text(encoding='utf-8'));self.reader=FormulaReader(self.work)
        self.pages=[];self.diagnostics=[]

    def prepared(self,page):
        path=self.work/'prepared'/(page['id']+'.json');path.parent.mkdir(exist_ok=True)
        image_digest=hashlib.sha256((self.source/page['rectified_path']).read_bytes()).hexdigest()
        ocr_digest=hashlib.sha256(json.dumps(page['ocr_lines'],sort_keys=True,ensure_ascii=False).encode('utf-8')).hexdigest()
        if path.exists():
            cached=json.loads(path.read_text(encoding='utf-8'))
            if cached.get('image_digest')==image_digest and cached.get('ocr_digest')==ocr_digest:return cached
        image_path=self.source/page['rectified_path']
        words=page['ocr_lines']
        if not any(line.get('words') for line in words):
            if not hasattr(self,'word_ocr'):
                from ocr_backends import create_ocr
                self.word_ocr=create_ocr('auto')
            words=self.word_ocr.recognize(image_path)
        from paddleocr import LayoutDetection
        if not hasattr(self,'detector'):
            self.detector=LayoutDetection(model_name='PP-DocLayout_plus-L',model_dir=str(ROOT/'models/PP-DocLayout_plus-L_infer'),
                device='cpu',enable_mkldnn=False,cpu_threads=4)
        fine=list(self.detector.predict(str(self.source/page['rectified_path']),threshold=.30,layout_nms=True))[0].json['res']['boxes']
        data={'image_digest':image_digest,'ocr_digest':ocr_digest,'words':words,'fine_layout':fine};path.write_text(json.dumps(data,ensure_ascii=False), encoding='utf-8');return data

    def word_line(self,line):
        a=line['bbox'];matches=[]
        for wordline in self.prep['words']:
            ratio=intersection(a,wordline['bbox'])/max(area(a),area(wordline['bbox']),1)
            if ratio>.4:matches.append((ratio,wordline))
        return max(matches,key=lambda v:v[0])[1] if matches else {'text':line['text'],'words':[],'bbox':a}

    def paragraph(self,line):
        original=line['text'];words=self.word_line(line).get('words',[])
        if ascii_math(original):
            return [{'latex':self.reader.read(self.rgb,line['bbox'],original,identifier=self.pid+'_line')}]
        if not words:return [{'text':original}]
        spans=[]
        for obj in self.prep['fine_layout']:
            if obj['label']!='formula' or obj['score']<.30:continue
            box=obj['coordinate'];a=line['bbox']
            if box[3]-box[1]>(a[3]-a[1])*1.6:continue
            if intersection(a,box)/max(1,min(area(a),area(box)))<.45:continue
            indices=[i for i,w in enumerate(words) if intersection(w['bbox'],box)/max(1,area(w['bbox']))>.18]
            if indices:spans.append((min(indices),max(indices),box))
        # Mathematical tuple suffixes and variable definitions are recognized as local spans.
        for i,w in enumerate(words):
            if w['text'].startswith('(') and ''.join(x['text'] for x in words[i:]).count(',')>=3:
                selected=words[i:];box=[min(z['bbox'][0] for z in selected),min(z['bbox'][1] for z in selected),
                     max(z['bbox'][2] for z in selected),max(z['bbox'][3] for z in selected)]
                spans.append((i,len(words)-1,box));break
        text=' '.join(w['text'] for w in words)
        if words and len(words)>=3 and words[2]['text'].startswith('(') and words[0]['text'] in ['=','3','V','∀','∃']:
            part=words[:2];spans.append((0,1,[min(z['bbox'][0] for z in part),min(z['bbox'][1] for z in part),max(z['bbox'][2] for z in part),max(z['bbox'][3] for z in part)]))
        elif words and re.match(r'^[3V∀∃][A-Za-z]',words[0]['text']):
            box=words[0]['bbox'];spans.append((0,0,box))
        if words and any(w['text'].casefold().startswith('such') for w in words[:9]):
            such=next(i for i,w in enumerate(words[:9]) if w['text'].casefold().startswith('such'))
            if such and ','.join(w['text'] for w in words[:such]).count(',')>=3:
                part=words[:such];spans.append((0,such-1,[min(z['bbox'][0] for z in part),min(z['bbox'][1] for z in part),max(z['bbox'][2] for z in part),max(z['bbox'][3] for z in part)]))
        is_index=next((i for i,w in enumerate(words[:4]) if w['text'].casefold()=='is'),None)
        if is_index and is_index<=3:
            start=1 if words[0]['text'] in ['•','●','-'] else 0
            prefix=''.join(z['text'] for z in words[start:is_index])
            if is_index>start and re.fullmatch(r'[A-ZΓΣδ]|q[0-9]|q_?(?:accept|reject)',prefix):
                part=words[start:is_index];box=[min(z['bbox'][0] for z in part),min(z['bbox'][1] for z in part),
                       max(z['bbox'][2] for z in part),max(z['bbox'][3] for z in part)]
                spans.append((start,is_index-1,box))
        spans.sort(key=lambda v:(v[0],-(v[1]-v[0])))
        result=[];position=0
        for first,last,box in spans:
            if first<position:continue
            if first>position:result.append({'text':' '.join(w['text'] for w in words[position:first])})
            hint=' '.join(w['text'] for w in words[first:last+1])
            if len(re.findall(r'\b[A-Za-z]{4,}\b',hint))>=2 and not re.search(r'[=<>≥≤∈∀∃]|\b(?:implies|xor)\b',hint,re.I) and not (hint.startswith('(') and hint.count(',')>=3):
                result.append({'text':hint});position=last+1;continue
            latex=self.reader.read(self.rgb,box,hint,identifier=self.pid+'_inline')
            if last-first<=1 and is_index and last<is_index:
                if latex.strip()==r'\sum':latex=r'\Sigma'
                if re.fullmatch(r'[A-Z]',hint) and re.search(r'\\(?:mathcal|mathbf|dot)\{?'+re.escape(hint),latex):latex=hint
            result.append({'latex':latex})
            position=last+1
        if position<len(words):result.append({'text':' '.join(w['text'] for w in words[position:])})
        if not spans:
            # Unambiguous inline ASCII arithmetic is encoded directly, preserving surrounding prose.
            pieces=re.split(r'(\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b\d+\s*/\s*\d+(?:\s*=\s*\d+(?:\.\d+)?%?)?|\b\d+(?:\.\d+)?\s*%)',original)
            return [{'latex':math_text(s)} if not re.fullmatch(r'\d{1,2}/\d{1,2}/\d{2,4}',s) and re.search(r'\d\s*[/％%]|\d.*%',s) else {'text':s} for s in pieces if s]
        return result

    def contained_lines(self,box):
        return [l for l in join_inline_fragments(self.page['ocr_lines']) if intersection(l['bbox'],box)/max(area(l['bbox']),1)>.45]

    def formula_group(self,block):
        box=block['bbox'];lines=self.contained_lines(box)
        prose=any(len(re.findall(r'\b[A-Za-z]{4,}\b',l['text']))>=2 and not re.search(r'\b(?:implies|iff|xor)\b',l['text'],re.I) for l in lines)
        if prose:return [{'kind':'paragraph','segments':self.paragraph(l)} for l in lines]
        x1,y1,x2,y2=clip_box(box,self.rgb.shape[1],self.rgb.shape[0]);gray=enhance_for_ocr(self.rgb)[y1:y2,x1:x2]
        # A vertical sequence of circled step numbers is stronger row evidence than
        # white-space projections through stacked fraction numerators/denominators.
        margin=min(56,gray.shape[1]);_,_,stats,_=cv2.connectedComponentsWithStats(np.uint8(gray[:,:margin]<165))
        steps=sorted([v for v in stats[1:] if 20<=v[2]<=45 and 23<=v[3]<=50 and .6<v[2]/v[3]<1.6],key=lambda v:v[1])
        if steps and (len(steps)>=2 or len(lines)==1):
            centers=[v[1]+v[3]/2 for v in steps];cuts=[0]+[(a+b)/2 for a,b in zip(centers,centers[1:])]+[y2-y1]
            left=x1+max(v[0]+v[2] for v in steps)+7;output=[]
            for index,(top,bottom) in enumerate(zip(cuts,cuts[1:])):
                row=[left,y1+int(top),x2,y1+int(bottom)]
                hints=[l for l in lines if intersection(l['bbox'],row)/max(area(l['bbox']),1)>.35]
                hint=' '.join(l['text'] for l in sorted(hints,key=lambda z:z['bbox'][0]))
                output.append({'kind':'math','latex':self.reader.read(self.rgb,row,hint,identifier=self.pid+'_'+block['id']+f'_{index}')})
            return output
        if len(lines)==1:
            return [{'kind':'math','latex':self.reader.read(self.rgb,box,lines[0]['text'],identifier=self.pid+'_'+block['id'])}]
        counts=(gray<165).sum(axis=1);runs=[];start=None
        for i,v in enumerate(counts):
            if v>=3 and start is None:start=i
            if v<3 and start is not None:runs.append([start,i]);start=None
        if start is not None:runs.append([start,len(counts)])
        rows=[]
        for a,b in runs:
            if rows and a-rows[-1][1]<2:rows[-1][1]=b
            else:rows.append([a,b])
        if not rows:rows=[[0,y2-y1]]
        # Avoid treating a fraction numerator and denominator as separate formulas.
        merged=[]
        for a,b in rows:
            if merged and min(b-a,merged[-1][1]-merged[-1][0])<18 and a-merged[-1][1]<10:merged[-1][1]=b
            else:merged.append([a,b])
        if len(merged)==1 and len(lines)>1:
            anchors=sorted((l['bbox'][1]+l['bbox'][3])/2 for l in lines)
            if all(b-a>25 for a,b in zip(anchors,anchors[1:])):
                cuts=[y1]+[(a+b)/2 for a,b in zip(anchors,anchors[1:])]+[y2]
                merged=[[int(a-y1),int(b-y1)] for a,b in zip(cuts,cuts[1:])]
        output=[]
        for index,(a,b) in enumerate(merged):
            row=[x1,max(y1,y1+a-1),x2,min(y2,y1+b+1)]
            hints=[l for l in lines if intersection(l['bbox'],row)/max(area(l['bbox']),1)>.35]
            hint=' '.join(l['text'] for l in sorted(hints,key=lambda z:z['bbox'][0]))
            # Circled step numbers form a separate, non-mathematical left margin.
            if row[2]-row[0]>350 and self.pid:
                patch=gray[max(0,a):b,:min(55,gray.shape[1])]
                cs,_=cv2.findContours((patch<150).astype('uint8')*255,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
                circles=[cv2.boundingRect(c) for c in cs if 12<cv2.boundingRect(c)[2]<45 and 12<cv2.boundingRect(c)[3]<50
                         and .6<cv2.boundingRect(c)[2]/cv2.boundingRect(c)[3]<1.6]
                if circles:row[0]=x1+max(c[0]+c[2] for c in circles)+7
            output.append({'kind':'math','latex':self.reader.read(self.rgb,row,hint,identifier=self.pid+'_'+block['id']+f'_{index}')})
        return output

    def table(self,block):
        box=block['bbox'];lines=self.contained_lines(box);x1,y1,x2,y2=box
        headers=[l for l in lines if l['bbox'][1]<y1+(y2-y1)*.33 and re.search(r'\b(?:fraction|percentage)\b',l['text'],re.I)]
        if len(headers)>=2:
            headers=sorted(headers,key=lambda l:l['bbox'][0]);centers=[(l['bbox'][0]+l['bbox'][2])/2 for l in headers]
            cuts=[x1]+[(a+b)/2 for a,b in zip(centers,centers[1:])]+[x2]
            anchors=[l for l in lines if re.fullmatch(r'\d+\.\d+\s*%',l['text'].strip())]
            groups=merge_rows(anchors);ys=[np.mean([(l['bbox'][1]+l['bbox'][3])/2 for l in g]) for g in groups]
            if len(ys)>=2:
                ycuts=[max(y1,min(l['bbox'][3] for l in headers))]+[(a+b)/2 for a,b in zip(ys,ys[1:])]+[y2]
                rows=[[{'text':l['text']}] for l in headers];outrows=[rows]
                for ri,(top,bottom) in enumerate(zip(ycuts,ycuts[1:])):
                    cells=[]
                    reference=next((math_text(l['text']) for l in anchors if top<(l['bbox'][1]+l['bbox'][3])/2<bottom),None)
                    for ci,(left,right) in enumerate(zip(cuts,cuts[1:])):
                        cell=[left,top,right,bottom]
                        contained=[l for l in lines if left<(l['bbox'][0]+l['bbox'][2])/2<right and top<(l['bbox'][1]+l['bbox'][3])/2<bottom]
                        hint=' '.join(l['text'] for l in contained)
                        if re.fullmatch(r'\d+\.\d+\s*%',hint.strip()):cells.append([{'latex':math_text(hint)}])
                        else:cells.append([{'latex':self.reader.read(self.rgb,cell,hint,force=True,identifier=self.pid+f'_cell_{ri}_{ci}',numeric_target=reference if ci==2 else None)}])
                    outrows.append(cells)
                return {'kind':'table','rows':outrows}
        # Ruled and unruled ordinary tables: retain text/number cells, not a screenshot.
        words=[w for l in self.prep['words'] for w in l.get('words',[]) if intersection(w['bbox'],box)/max(1,area(w['bbox']))>.6]
        if not words:words=lines
        gray=enhance_for_ocr(self.rgb)[int(y1):int(y2),int(x1):int(x2)]
        ink=(gray<165).astype('uint8')*255
        vertical=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((max(20,int((y2-y1)*.3)),1),np.uint8))
        projection=(vertical>0).sum(axis=0);xlines=np.flatnonzero(projection>(y2-y1)*.35);clusters=[]
        for value in xlines:
            if clusters and value-clusters[-1][-1]<=3:clusters[-1].append(int(value))
            else:clusters.append([int(value)])
        borders=[x1+float(np.mean(c)) for c in clusters]
        if len(borders)>=3:cuts=borders
        else:
            numeric=[w for w in words if re.fullmatch(r'-?\d+(?:\.\d+)?',w['text'])]
            split=float(np.median([w['bbox'][0] for w in numeric]))-8 if numeric else (x1+x2)/2
            split=max(x1+(x2-x1)*.35,min(x1+(x2-x1)*.75,split));cuts=[x1,split,x2]
        rows=[]
        for group in merge_rows(words,.45):
            cells=[[] for _ in range(len(cuts)-1)]
            for word in group:
                center=(word['bbox'][0]+word['bbox'][2])/2
                col=next((i for i in range(len(cuts)-1) if cuts[i]<=center<=cuts[i+1]),0)
                cells[col].append(word['text'])
            if len(cells)==2:
                merged=' '.join(cells[0]);match=re.fullmatch(r'([A-Za-z][A-Za-z ]*?)(-?\d+\.\d+)',merged)
                if match and not cells[1]:cells=[[match.group(1).strip()],[match.group(2)]]
            rows.append([[{'text':' '.join(c)}] for c in cells])
        return {'kind':'table','rows':rows}

    def build(self):
        for page in self.doc['pages']:
            self.page=page;self.pid=page['id'];self.rgb=np.array(Image.open(self.source/page['rectified_path']).convert('RGB'))
            self.prep=self.prepared(page);items=[]
            self.reader.percentage_context=sum('percentage' in l['text'].casefold() for l in page['ocr_lines'])>=2
            for block in page['blocks']:
                kind=block['type']
                if kind=='ignore':continue
                if kind=='figure':
                    dest='figures/'+page['id']+'_'+block['id']+'.png';shutil.copy2(self.source/block['crop_path'],self.out/dest)
                    items.append({'kind':'figure','path':dest,'width_fraction':min(1,(block['bbox'][2]-block['bbox'][0])/page['rectified_size'][0]*1.25)})
                elif kind=='table':items.append(self.table(block))
                elif kind=='formula':items.extend(self.formula_group(block))
                else:items.append({'kind':'paragraph','segments':self.paragraph(block)})
            self.pages.append({'items':items})
            print(page['source_name'],len(items),'content blocks',len(self.reader.records),'formula transcriptions',flush=True)
            (self.out/'content.json').write_text(json.dumps({'pages':self.pages},ensure_ascii=False,indent=2), encoding='utf-8')
            (self.out/'formulas.json').write_text(json.dumps(self.reader.records,ensure_ascii=False,indent=2), encoding='utf-8')
        return {'pages':self.pages}


PREAMBLE=r'''\documentclass[11pt,a4paper]{article}
\usepackage[margin=22mm]{geometry}
\usepackage{fontspec,xeCJK,amsmath,amssymb,graphicx,booktabs,array,adjustbox,enumitem}
__NOTES_FONTS__
\pagestyle{empty}
\setlength{\parindent}{0pt}
\setlength{\parskip}{6pt}
\setlength{\emergencystretch}{3em}
\renewcommand{\arraystretch}{1.8}
\begin{document}
'''


def segments_tex(segments):
    return ' '.join(r'\('+s['latex']+r'\)' if 'latex' in s else text_tex(s.get('text','')) for s in segments)


def paragraph_tex(segments):
    result=[];pending=[]
    for segment in segments:
        latex=segment.get('latex','')
        if latex and (len(latex)>150 or re.search(r'\\begin\{(?:array|aligned|cases|[pbvBV]?matrix)',latex)):
            if pending:result.append(segments_tex(pending)+r'\par');pending=[]
            result.append(r'\begin{center}\begin{adjustbox}{max width=\linewidth}$\displaystyle '+latex+r'$\end{adjustbox}\end{center}')
        else:pending.append(segment)
    if pending:result.append(segments_tex(pending)+r'\par')
    return '\n'.join(result)


def make_tex(content):
    rows=[PREAMBLE.replace('__NOTES_FONTS__',latex_font_setup())]
    def table_tex(item):
        cells=item['rows'];n=max((len(r) for r in cells),default=1)
        result=[r'\begin{adjustbox}{max width=\linewidth}\begin{tabular}{'+r'@{\hspace{1.5em}}'.join('l' for _ in range(n))+r'}\toprule']
        for ri,row in enumerate(cells):
            result.append(' & '.join(segments_tex(c) for c in row)+r' \\'+(r'\midrule' if ri==0 else ''))
        result.append(r'\bottomrule\end{tabular}\end{adjustbox}')
        return '\n'.join(result)
    for pi,page in enumerate(content['pages']):
        if pi:rows.append(r'\clearpage')
        paired=set()
        for ii,item in enumerate(page['items']):
            if ii in paired:continue
            rows.append(r'\typeout{CONTENT_ITEM_'+str(pi)+'_'+str(ii)+'}')
            if item['kind']=='figure' and ii+1<len(page['items']) and page['items'][ii+1]['kind']=='table':
                rows.append(r'\noindent\begin{minipage}[t]{.56\linewidth}\vspace{0pt}\includegraphics[width=\linewidth]{'+item['path']+r'}\end{minipage}\hfill\begin{minipage}[t]{.42\linewidth}\vspace{0pt}')
                rows.append(r'\typeout{CONTENT_ITEM_'+str(pi)+'_'+str(ii+1)+'}')
                rows.append(table_tex(page['items'][ii+1])+r'\end{minipage}\par')
                paired.add(ii+1);continue
            if item['kind']=='heading':rows.append(r'{\large\bfseries '+segments_tex(item['segments'])+r'\par}')
            elif item['kind']=='paragraph':rows.append(paragraph_tex(item['segments']))
            elif item['kind']=='math':rows.append(r'\begin{center}\begin{adjustbox}{max width=\linewidth}$\displaystyle '+item['latex']+r'$\end{adjustbox}\end{center}')
            elif item['kind']=='figure':rows.append(r'\begin{center}\includegraphics[width='+str(round(item['width_fraction'],3))+r'\linewidth]{'+item['path']+r'}\end{center}')
            elif item['kind']=='table':
                rows.append(r'\begin{center}'+table_tex(item)+r'\end{center}')
    rows.append(r'\end{document}')
    return '\n'.join(rows)


def compile_content(content,out):
    out=Path(out).resolve();tex=out/'content.tex'
    # Persist costly transcription even if TeX is missing or compilation fails.
    out.mkdir(parents=True,exist_ok=True)
    (out/'content.json').write_text(json.dumps(content,ensure_ascii=False,indent=2),encoding='utf-8')
    tex.write_text(make_tex(content),encoding='utf-8')
    from tex_support import check_tex_environment
    engine=check_tex_environment()
    records=json.loads((out/'formulas.json').read_text(encoding='utf-8')) if (out/'formulas.json').exists() else []
    changes=[];failed_math=set()
    def repair(latex):
        failed_math.add(latex)
        record=next((r for r in records if r['latex']==latex),None)
        if record:
            for candidate in record['candidates']:
                alternative=clean_math(candidate['latex'])
                if alternative not in failed_math and math_risk(alternative)<100:return alternative
            hint=record['hint']
            if hint:
                fallback=math_text(hint)
                if math_risk(fallback)<100 and fallback!=latex:return fallback
        # Automatic syntax repair retains recognized glyphs without falling back to a bitmap.
        plain=re.sub(r'\\(?:begin|end)\{[^{}]*\}(?:\{[lcr| ]+\})?', '',latex)
        plain=plain.replace('&',r'\;').replace(r'\\',r'\quad ')
        return plain if math_risk(plain)<100 else r'\text{'+text_tex(re.sub(r'\\[A-Za-z]+','',latex).replace('{','').replace('}',''))+'}'
    for attempt in range(20):
        tex.write_text(make_tex(content),encoding='utf-8')
        result=subprocess.run([engine,'-no-shell-escape','-interaction=nonstopmode','-halt-on-error',
            '-output-directory='+str(out),str(tex)],cwd=out,capture_output=True,text=True,timeout=90, encoding='utf-8', errors='replace')
        (out/'compile.log').write_text(result.stdout+'\n'+result.stderr, encoding='utf-8')
        if result.returncode==0:break
        markers=re.findall(r'CONTENT_ITEM_(\d+)_(\d+)',result.stdout)
        if not markers:raise RuntimeError('LaTeX environment failed; see '+str(out/'compile.log'))
        pi,ii=map(int,markers[-1]);item=content['pages'][pi]['items'][ii]
        def fix(segment):
            if 'latex' in segment:
                before=segment['latex'];segment['latex']=repair(before);changes.append({'before':before,'after':segment['latex']})
        if item['kind']=='math':fix(item)
        elif item['kind'] in {'paragraph','heading'}:
            for segment in item['segments']:fix(segment)
        elif item['kind']=='table':
            for row in item['rows']:
                for cell in row:
                    for segment in cell:fix(segment)
        else:raise RuntimeError('Non-formula LaTeX failure; see '+str(out/'compile.log'))
    else:raise RuntimeError('Automatic LaTeX repair exhausted; see '+str(out/'compile.log'))
    (out/'content.json').write_text(json.dumps(content,ensure_ascii=False,indent=2), encoding='utf-8')
    (out/'automatic_diagnostics.json').write_text(json.dumps({'compile_repairs':changes,'human_action_required':False},ensure_ascii=False,indent=2), encoding='utf-8')
    shutil.copy2(out/'content.pdf',out/'notes.pdf')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path);p.add_argument('--output',type=Path,default=ROOT/'sample_run_latex')
    p.add_argument('--work',type=Path,default=ROOT/'.cache/formulas');p.add_argument('--compile-only',action='store_true')
    args=p.parse_args()
    if not args.compile_only and args.source is None:p.error('--source is required unless --compile-only is used')
    os.environ.setdefault('PADDLE_PDX_CACHE_HOME',str(args.work/'cache'));os.environ.setdefault('MPLCONFIGDIR',str(args.work/'mpl'))
    os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK','True')
    if args.compile_only:content=json.loads((args.output/'content.json').read_text(encoding='utf-8'))
    else:content=ContentBuilder(args.source,args.output,args.work).build()
    compile_content(content,args.output)
    print('Created',args.output/'notes.pdf')


if __name__=='__main__':main()
