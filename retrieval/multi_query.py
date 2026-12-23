from .retrievers import reciprocal_rank_fusion

def generate_query_variants(query, gemini_client=None, model="gemini-2.5-flash", count=3):
    """Generate alternative search phrasings; deterministic fallback keeps offline mode usable."""
    if gemini_client is not None:
        try:
            prompt=f"Generate {count} concise alternative search queries for the question below. Return one query per line, no numbering.\nQuestion: {query}"
            response=gemini_client.models.generate_content(model=model,contents=prompt)
            variants=[x.strip('- •0123456789.\t') for x in (response.text or '').splitlines() if x.strip()]
            if variants: return list(dict.fromkeys([query]+variants[:count]))
        except Exception:
            pass
    terms=query.split()
    variants=[query]
    if len(terms)>3: variants.append(' '.join(terms[:max(2,len(terms)//2)]))
    variants.append(' '.join(terms)+' meaning explanation')
    return list(dict.fromkeys(variants))

def multi_query_search(query, search_fn, top_k=5, gemini_client=None, model="gemini-2.5-flash"):
    variants=generate_query_variants(query,gemini_client,model)
    lists=[search_fn(q,top_k=max(top_k*2,top_k)) for q in variants]
    return reciprocal_rank_fusion(lists,top_k=top_k)
