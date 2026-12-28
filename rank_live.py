"""Only relative priorities are returned. The user's own record requires no reference."""
from rank_model import compare, context
from rank_later_predict import compare as later


def explain(ch,signal):
    s = context(signal,len(ch))
    methods = {**compare(ch,s),**later(ch,s)}
    return {"rank_"+key:value.mean(0).tolist() for key,value in methods.items()}
