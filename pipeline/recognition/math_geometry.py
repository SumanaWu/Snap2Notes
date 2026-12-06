"""Local geometry cues for handwritten superscripts."""
import cv2
import numpy as np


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
