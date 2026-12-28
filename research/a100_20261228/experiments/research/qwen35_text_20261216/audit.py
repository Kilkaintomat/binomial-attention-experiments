"""Baselines available without learning. Validation only."""
from chains import examples,DEPTHS,clutrr,WORDS
from collections import Counter
import json
from pathlib import Path
import numpy as np
def mean(rows):return sum(rows)/len(rows)
def analyze():
    result={}
    for task in ('vt','pronto','stepgame','phop'):
        for d in DEPTHS:
            for v in (('iid','no_adjacent') if task=='phop' else ('direct','shuffle')):
                rows=examples(task,d,7730600+d,v,128)
                scores={'majority':max(Counter(y for _,y in rows).values())/len(rows)}
                if task=='vt':
                    scores['last_color']=mean([[t for t in x if 16<=t<20][-1]-16==y for x,y in rows])
                    assert scores['last_color']==.25
                elif task=='pronto':
                    scores['last_polarity']=mean([int([t for t in x if t in (5,7)][-1]==5)==y for x,y in rows])
                    assert scores['last_polarity']==.5
                elif task=='stepgame':
                    scores['last_direction']=mean([[t for t in x if 32<=t<=40][-1]-32==y for x,y in rows])
                    scores['query_edge_only']=mean([next(w for a,w in zip(x,x[1:]) if a==x[-4] and 32<=w<=40)-32==y for x,y in rows])
                else:
                    scores['last_symbol']=mean([x[-d-2]-48==y for x,y in rows])
                    scores['bottom']=mean([y==4 for _,y in rows])
                result[f'{task}/d{d}/{v}']=scores
    return result

if __name__=='__main__':
    out=analyze()
    for task in ('vt','pronto','phop','stepgame'):
        print(task, 'd32',[(k,v) for k,v in out.items() if k.startswith(task+'/d32/')])
    Path('runs/shortcut.json').write_text(json.dumps(out,indent=2))
    _,labels,words=clutrr()
    Path('runs/vocab.json').write_text(json.dumps(dict(synthetic=WORDS,relations=labels,clutrr_words=words),indent=2))
