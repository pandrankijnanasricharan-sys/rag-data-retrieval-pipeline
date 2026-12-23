import re, hashlib
import numpy as np
from .models import Chunk

def _recursive(text, size, overlap):
    separators=["\n\n","\n",". "," ",""]
    pieces=[text]
    for sep in separators:
        if all(len(x)<=size for x in pieces): break
        out=[]
        for piece in pieces:
            if len(piece)<=size: out.append(piece); continue
            if not sep: out.extend(piece[i:i+size] for i in range(0,len(piece),max(1,size-overlap))); continue
            cur=""
            for part in piece.split(sep):
                candidate=(cur+sep+part) if cur else part
                if len(candidate)>size and cur:
                    out.append(cur); tail=cur[-overlap:] if overlap else ""; cur=tail+(sep if tail else "")+part
                else: cur=candidate
            if cur: out.append(cur)
        pieces=out
    return [x.strip() for x in pieces if x.strip()]

def _sentence(text,size,overlap):
    units=re.split(r"(?<=[.!?])\s+",text); out=[]; cur=""
    for unit in units:
        cand=(cur+" "+unit).strip()
        if len(cand)>size and cur: out.append(cur); cur=unit
        else: cur=cand
    if cur: out.append(cur)
    return out

def _semantic(text,size,overlap,embedder):
    sentences=_sentence(text,max(80,size),0)
    if len(sentences)<2 or embedder is None: return _recursive(text,size,overlap)
    # Split where adjacent sentence embeddings have unusually low cosine similarity.
    try:
        vec=np.asarray(embedder.embed_documents(sentences),dtype='float32'); norms=np.linalg.norm(vec,axis=1,keepdims=True); vec=vec/np.maximum(norms,1e-12)
        sims=np.sum(vec[:-1]*vec[1:],axis=1); threshold=float(np.quantile(sims,0.30))
    except Exception: return _recursive(text,size,overlap)
    groups=[]; cur=sentences[0]
    for i,s in enumerate(sentences[1:]):
        if sims[i]<threshold or len(cur)+len(s)+1>size:
            groups.append(cur); cur=s
        else: cur += " "+s
    if cur: groups.append(cur)
    return groups

def make_chunks(records, document_id, document_name, strategy="recursive", chunk_size=700, overlap=100, embedder=None):
    strategy=strategy.lower(); children=[]; parents=[]
    allowed={"fixed","recursive","sentence","markdown","semantic"}
    if strategy not in allowed: raise ValueError(f"strategy must be one of {sorted(allowed)}")
    for record_no,record in enumerate(records):
        raw=record.get('text','') or ''
        text=re.sub(r"[ \t]+"," ",raw).strip()
        if not text: continue
        if strategy=="fixed":
            step=max(1,chunk_size-overlap); pieces=[text[i:i+chunk_size].strip() for i in range(0,len(text),step)]
        elif strategy=="sentence": pieces=_sentence(text,chunk_size,overlap)
        elif strategy=="markdown":
            # Keep heading hierarchy with each section; oversized sections are recursively split.
            sections=re.split(r"(?m)(?=^#{1,6}\s+)",raw); pieces=[]; heading=""
            for section in sections:
                if not section.strip(): continue
                lines=section.strip().splitlines(); heading=lines[0].strip() if lines[0].lstrip().startswith('#') else heading
                body=section.strip(); prefix=(heading+"\n") if heading and not body.startswith(heading) else ""
                pieces.extend(_recursive(prefix+body,chunk_size,overlap))
        elif strategy=="semantic": pieces=_semantic(text,chunk_size,overlap,embedder)
        else: pieces=_recursive(text,chunk_size,overlap)
        for i,piece in enumerate(pieces):
            pid=hashlib.sha1(f"{document_id}:{record_no}:{i}:parent".encode()).hexdigest()[:16]
            parent=Chunk(pid,document_id,document_name,piece,i,page=record.get('page'),metadata={'level':'parent','strategy':strategy})
            parents.append(parent)
            for j,child_text in enumerate(_recursive(piece,max(120,chunk_size//2),min(30,overlap//2)) or [piece]):
                cid=hashlib.sha1(f"{pid}:{j}:child".encode()).hexdigest()[:16]
                children.append(Chunk(cid,document_id,document_name,child_text,len(children),parent_id=pid,page=record.get('page'),metadata={'level':'child','parent_index':i,'strategy':strategy}))
    return children,parents
