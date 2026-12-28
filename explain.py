"""Turns a question into an explanation built from the papers: what is asked, which sentences answer it, and in which order to tell them.

Pagelvo's network was trained from scratch to find and to copy, not to write. So this file never invents a sentence. It works out what kind of
question it is, picks complete sentences that answer it, removes what only makes sense inside the paper (reference numbers, "see Section 3"),
swaps stiff words for plain ones, and puts them in the order a person would explain them: the short answer, how it works, why it matters, the
diagram, what to keep in mind. Every sentence keeps its source.

    answer(library, "How does multi-head attention work?") -> {answer, sources, figures, quotes, next, note, focus, kind, refused}
    digest(library, doc)                                    -> {problem, method, data, results, limits}
"""
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from reader import mend, ocr_lines

# ---------------------------------------------------------------- reading a passage as sentences

STARTERS = (r"(?:We|The|An?|In|To|This|These|Those|Our|While|For|On|It|Since|Similarly|Most|As|If|When|With|From|By|At|One|Each|Given|There|Although|"
            r"Because|During|After|Before|Many|Some|Several|Recent|Recently|Here|Consider|Let|Suppose|Unlike|Instead|Both|All|Another|Following|Using|"
            r"Based|Despite|First|Under|Among|Between|However|Moreover|Furthermore|Finally|Thus|Therefore|Such|They|Their|Its|Is|Are|Can|How|What|Why)\b")
HEAD_WORD = r"(?:[A-Z(“\"][\w’'()“”\"/&-]*:?|of|and|for|the|in|to|with|on|a|an|via|from|by|as|our|its|at|or|against|between|without|through|under|is|are|&|vs\.?|–|—|-)"
NUMBERED = re.compile(rf"(?:\d+(?:\.\d+)*|[A-H](?:\.\d+)+|[IVX]+\.)\.?\s+((?:{HEAD_WORD}\s+){{1,11}}?)(?={STARTERS})")
INLINE_HEAD = re.compile(rf"\s(?=\d+(?:\.\d+)+\.?\s+(?:{HEAD_WORD}\s+){{1,9}}?{STARTERS})")
CAPS = re.compile(r"((?:[A-Z]\s+)?(?:[A-Z][A-Z\d,:’'-]+\s+){3,})(?=[A-Z][a-z]|A [a-z])")
RUN_IN = re.compile(r"((?:[A-Z][\w’'&-]*:?\s+){1,6}?)(?=(?:We|The|An?|In|To|This|These|Our|During|For|When|If|It|As|Since|While|There|Similar|Among|Although|By|With|From|Most|Many|Some|"
        r"Several|Recent|Despite|On|At|One)\s+[a-z]|" r"In (?:Figure|Table|Section|Appendix)\s)")
NOT_HEAD = re.compile(rf"^{STARTERS}|^(?:Figure|Table|Section|Not|No|So|But|And|Or|Then|Also|Where|That|Which|Who|Yes)\b")
ABBREV = re.compile(rf"\b(et al|e\.g|i\.e|cf|vs|resp|approx|[Ff]igs?|[Ee]qs?|[Ss]ecs?|[Tt]ab|[Aa]pp|No|Dr|Prof|Inc|w\.r\.t|[A-Z](?!\.\s+{STARTERS}))\.\s+")
CITE_GROUP = re.compile(r"\s*[\[(](?=[^()\[\]]*(?:et al|&|\band\b|;|[A-Z][\w’'-]+,? (?:19|20)\d\d))[^()\[\]]{0,300}\b(?:19|20)\d\d[a-z]?\b[^()\[\]]{0,140}[\])]")
CITE_NUM = re.compile(r"\s*\[\s*\d+(?:\s*[,;–-]\s*\d+)*\s*\]")
REF = r"(?:Figures?|Figs?\.?|Tables?|Sections?|Sec\.?|§+|Appendix|Appendices|App\.?|Eqs?\.?|Equations?|Algorithms?|Chapter|Theorem|Lemma)"
CROSS_REF = re.compile(rf"\s*\((?:see|cf\.?|shown in|e\.g\.,?|also)?\s*(?:also\s+)?(?:{REF}|row|column|left|right|top|bottom)\b[^()]*(?:\([^()]*\)[^()]*)*\)", re.I)
CROSS_CLAUSE = re.compile(rf",?\s*\b(?:(?:as|which (?:is|are)|and (?:is|are)|is|are)\s+)?(?:described|discussed|shown|explained|detailed|presented|defined|listed|depicted|illustrated|"
        rf"summari[sz]ed|reported|outlined|seen|introduced)\s+"
        rf"(?:further |below |above |later |in detail )?in\s+(?:the (?:left|right|top|bottom)[^,.]{{0,24}}? of )?{REF}\s*[\w.]*(?:\s*(?:and|,|–|-)\s*(?:\d[\w.]*|"
        rf"[A-H]\b))?(?:, respectively)?", re.I)
CROSS_OPEN = re.compile(rf"^(?:As (?:noted|shown|seen|described|mentioned|discussed|depicted|illustrated|reported|can be seen) in {REF}\s*[\w.]*,?|(?:In|From|"
        rf"Following) {REF}\s*[\w.]*(?:\s+rows?\s*\([A-Z]\))?,)\s*", re.I)
CROSS_NESTED = re.compile(rf"\s*\((?:[^()]|\([^()]*\))*\b(?:in|see) {REF}\s*[\w.]+\)", re.I)

FORMULA = re.compile(rf"^(?=.{{0,200}}?[=∈×√∑∥≤≥])(.{{3,300}}?)\s(?={STARTERS}\s[a-z]{{2,}})")
ISSUE = r"To (?:address|solve|tackle|bridge|fill|close|resolve|overcome|remedy) (?:(?:this|these|those|such)(?: [\w-]+){0,3}|the (?:gap|issue|problem|challenge|limitation|shortcoming)s?)(?=,)|Based on (?:this|these|that|the above) [\w-]+(?: [\w-]+){0,2}(?=,)"

VERB = re.compile(r"\b(?:is|are|was|were|be|been|has|have|had|can|could|may|might|must|will|would|should|do|does|did|cannot|can’t|don’t|doesn’t|isn’t|aren’t|found|led|made|took|gave|"
        r"built|chose|drew|kept|held|grew|arose|became|began|came|got|" r"knew|meant|ran|saw|sent|told|won|wrote|"
        r"(?:show|allow|enabl|requir|provid|mak|tak|giv|find|learn|train|produc|generat|follow|consist|contain|includ|propos|present|introduc|achiev|improv|reduc|increas|perform|comput|"
        r"appl|employ|becom|remain|lead|caus|help|prevent|depend|describ|"
        r"defin|refer|mean|occur|happen|involv|represent|assign|select|exploit|inject|evaluat|measur|compar|suggest|argu|believ|consider|demonstrat|outperform|surpass|exceed|yield|obtain|"
        r"receiv|send|return|call|combin|replac|add|remov|ensur|protect|"
        r"defend|detect|fail|suffer|need|want|seek|aim|focus|rel|work|act|behav|encourag|optimi[sz]|maximi[sz]|minimi[sz]|develop|build|creat|explor|investigat|identif|analy[sz]|observ|"
        r"stat|claim|support|hurt|chang|keep|hold|exist|appear|seem|tend|"
        r"grow|aris|emerg|convert|transform|process|encod|decod|attend|shar|vary|vari|differ|split|cover|connect|us|run|deploy|manipulat|bypass|trick|craft|pos|rais|offer|serv|let|play|"
        r"plan|exhibit|acquir|pursu|decid|cho+s|ask|answer|respond|refus|try|tri|"
        r"get|go|come|start|begin|end|stop|turn|put|set|say|tell|think|know|see|look|write|read|execut|trigger|bring|carr|enter|form|assum|extend|modif|adjust|updat|collect|label|judg|"
        r"scor|rank|scal|counteract|inhibit|mask|normali[sz]|concatenat|project|multipl|divid|sampl|averag|initiali[sz]|embed|mimic|stack|reward|penali[sz]|punish|avoid|resist|"
        r"incentivi[sz])" r"(?:e|es|s|ed|d|ies|ied|y)?)\b")
# Papers of every field: weaker evidence of a sentence, because many of these are nouns as well. "we", "it" and "which" need a verb after them.
MORE_VERBS = re.compile(r"\b(?:[Ww]e|[Tt]hey|[Ii]t|which|who)\s+[a-z]{3,}|\b(?:"
        r"absorb|accelerat|accept|access|accommodat|accompan|account|accumulat|activat|adapt|admit|adopt|affect|aggregat|agree|align|allocat|alter|amplif|anchor|approximat|arrang|assembl|"
        r"associat|attach|attempt|attract|attribut|"
        r"augment|automat|balanc|bear|beat|bend|bind|block|bond|boost|borrow|bound|break|bridg|broaden|burn|buy|calculat|calibrat|cancel|captur|cast|cataly[sz]|catch|categori[sz]|"
        r"characteri[sz]|charg|check|circulat|cit|clarif|"
        r"classif|clean|clear|climb|cluster|coat|coincid|collaps|collid|compensat|compet|compil|complement|complet|complicat|compos|compress|compromis|conclud|condens|conduct|confirm|"
        r"confus|conserv|constitut|constrain|construct|"
        r"consult|consum|contract|contrast|contribut|control|converg|convey|cool|cooperat|coordinat|cop|correct|correlat|correspond|corrupt|cost|count|coupl|crash|cross|crystalli[sz]|"
        r"cultivat|cur|cut|damag|damp|deal|decay|declin|"
        r"decompos|decreas|dedicat|deduc|deem|deepen|deform|degrad|delay|delet|deliver|denot|den|depart|deplet|deposit|deriv|descend|deserv|destroy|deteriorat|determin|deviat|devot|"
        r"diagnos|dictat|di|diffus|digest|diminish|direct|"
        r"disabl|disappear|discard|discharg|disclos|discover|discuss|disperse|display|dissipat|dissolv|distinguish|distort|distribut|diverg|dominat|doubl|draw|drift|driv|drop|dr|duplicat|"
        r"earn|eas|eat|elevat|eliminat|elicit|embod|"
        r"emit|emphasi[sz]|enclos|encounter|endur|engag|enhanc|enjoy|enlarg|enrich|entail|enumerat|equal|equip|eras|erod|escap|establish|estimat|etch|evaporat|evolv|exchang|excit|exclud|"
        r"exert|exhaust|expand|expect|expel|experienc|"
        r"expir|explain|explod|export|expos|express|extract|extrapolat|fabricat|fac|facilitat|fall|falsif|feed|feel|fight|fill|filter|fir|fit|fix|flip|float|flow|fluctuat|fold|forc|"
        r"forget|formulat|fractur|freez|furnish|fus|gain|"
        r"gather|gaug|generali[sz]|govern|grant|grasp|guarante|guid|halt|halv|hamper|handl|harden|harm|harvest|heat|hinder|hit|host|hydroly[sz]|hypothesi[sz]|ignit|ignor|illuminat|"
        r"illustrat|imitat|immers|impair|imped|implant|"
        r"implement|impl|import|impos|incorporat|incur|index|indicat|induc|infect|infer|inflat|influenc|inform|inhabit|inherit|initiat|insert|inspect|inspir|install|instruct|insulat|"
        r"integrat|intend|intensif|interact|interconnect|"
        r"interfer|interpolat|interpret|interrupt|intersect|interven|invad|invent|invert|invest|invit|invok|ioni[sz]|irradiat|isolat|iterat|join|jump|justif|kill|lack|last|launch|lay|"
        r"leak|lean|leav|lie|lift|limit|link|list|liv|"
        r"load|locali[sz]|locat|lock|los|lower|magnif|maintain|manag|manufactur|mark|match|matter|matur|mediat|melt|merg|migrat|min|miss|mitigat|mix|mobili[sz]|moderat|modulat|monitor|"
        r"motivat|mount|mov|mutat|narrow|navigat|"
        r"necessitat|neglect|neutrali[sz]|not|notic|notif|nucleat|obey|obscur|occup|offset|omit|open|operat|oppos|orbit|organi[sz]|orient|originat|oscillat|overcome|overheat|overlap|"
        r"overload|overrid|own|oxidi[sz]|pack|pair|"
        r"parti[ct]ipat|partition|pass|pay|peak|penetrat|permit|persist|phosphorylat|pick|plac|point|polari[sz]|possess|power|preced|precipitat|predict|prefer|prescrib|preserv|press|"
        r"presum|prevail|print|prioriti[sz]|proceed|"
        r"progress|prohibit|proliferat|prolong|promis|promot|propagat|prov|publish|pull|pump|purchas|purif|push|qualif|quantif|quench|radiat|rang|reach|react|reali[sz]|recall|reced|"
        r"recogni[sz]|recombin|recommend|reconstruct|record|"
        r"recover|recruit|rectif|recycl|redirect|reflect|refin|regain|regard|register|regulat|reinforc|reject|relat|relax|releas|reliev|render|renew|repair|repeat|repel|report|reproduc|"
        r"request|reserv|reset|resid|resolv|resonat|"
        r"rest|restor|restrict|result|resum|retain|retriev|reus|reveal|revers|review|revis|revolv|rid|ris|roll|rotat|rul|satisf|saturat|sav|scan|scatter|schedul|screen|seal|search|secret|"
        r"secur|segment|segregat|sell|sens|separat|"
        r"sequenc|serv|settl|shap|shift|shorten|shrink|shut|sign|signal|signif|simplif|simulat|sink|sit|skip|slid|slip|slow|smooth|soften|solidif|solv|sort|span|speciali[sz]|specif|spend|"
        r"spin|spread|squeez|stabili[sz]|stall|stand|"
        r"standardi[sz]|stay|stem|step|stick|stimulat|stor|strain|strengthen|stress|stretch|strik|strip|striv|structur|struggl|submit|substitut|subtract|succeed|suffic|suit|sum|"
        r"summari[sz]|supervis|suppl|suppress|surround|surviv|"
        r"suspend|sustain|swap|sweep|swell|switch|synchroni[sz]|synthesi[sz]|tackl|tailor|target|terminat|threaten|throttl|throw|tie|tighten|tilt|tolerat|touch|trac|track|trad|transcrib|"
        r"transfer|translat|transmit|transport|trap|"
        r"travel|treat|tripl|tun|twist|underg|underl|underestimat|undermin|unif|unit|unlock|upgrad|urg|validat|vanish|ventilat|verif|vibrat|view|violat|visuali[sz]|wait|walk|warm|warn|"
        r"wast|watch|weaken|wear|weigh|widen|win|" r"withdraw|withstand|worr|wrap" r")(?:e|es|s|ed|d|ies|ied|y|[bdglmnprt]ed)?\b")
CONNECTIVE = re.compile(rf"^(?:{ISSUE}|"
        r"However|Moreover|Furthermore|Additionally|In addition|Therefore|Thus|Hence|Consequently|As a (?:result|consequence)|Similarly|Likewise|Also|But|And|So|Yet|"
        r"Nevertheless|Nonetheless|Instead(?! of)|Then|Next|Finally|Lastly|Specifically|In particular|In fact|Indeed|Notably|Importantly|Interestingly|Surprisingly|"
        r"Unfortunately|Fortunately|Note that|Recall that|More (?:precisely|specifically|generally|importantly)|Concretely|Overall|In (?:summary|short|general|practice|essence|conclusion|"
        r"brief|other words)|"
        r"Generally(?: speaking)?|First(?:ly)?|Second(?:ly)?|Third(?:ly)?|For (?:example|instance)|On the other hand|On the one hand|In contrast|By contrast|Conversely|Meanwhile|Besides|"
        r"To (?:this|that) end|"
        r"Again|Still|Of course|To (?:this|that) end|To summarize|That is|Namely|Intuitively|Formally|Essentially|Crucially|To the best of our knowledge|(?:It is|It's) (?:important|worth|"
        r"useful) (?:to note|noting) that),?\s+(?:however,\s+)?")
LEANS = re.compile(r"^(?:For (?:example|instance)|In other words|That is|Namely|Then|Next|In contrast(?! to)|By contrast|Conversely|Instead(?! of)|On the other hand|Similarly(?! to)|"
        r"Likewise|So|And|But|Yet|Second|Third|Also)\b")
POINTS_BACK = re.compile(r"^(?:(?:Each|Both|All|One|Some|Most|Many|Any|Either|None|Few|Several) of (?:these|those|them|which)|This|These|Those|That|It|Its|They|Their|Them|Such|Here|There|"
        r"He|She|His|Her|Both|Another|Others?|Neither|Either|Doing so|Doing this|One is|"
        r"The (?:former|latter|same|above|second|third|fourth|other|first|last|two|three|remaining|resulting|corresponding|rest)|"
        r"(?:In|At|For|From|With|Under|By|On|Of|To|As|Given|Because of|Due to|Based on|Following|After|Similar to|Similarly to) (?:this|these|that|those|such|it|them|which|each case|"
        r"both cases|doing so|the above|(?:each|both|all|one|some|most|any|either|none) of (?:these|those|them|which))|"
        r"As (?:noted|mentioned|shown|described|discussed|depicted|stated|explained|before|above|such)|See)\b")
OWN = re.compile(r"^(?:In )?(?:[Tt]his|[Tt]he present) (?:paper|work|study|article|survey|report|thesis|review)\b")
JUNK = re.compile(r"\bin (?:the|our) (?:related work|appendix|supplementary?|following)\b|\[(?:user|agent|name|input|output|task|tool|goal)[^\]]{0,20}\]|\[yes\]|\[no\]|\[n/a\]|checklist|"
        r"did you |broader impact|thank .{0,40} for |equal contribution|corresponding author|all rights reserved|copyright|arxiv|preprint|"
        r"permission|et al\.?$|^\W*(?:figure|fig|table|algorithm|listing|equation|appendix)\b\.? ?\w{0,4}[:.]|https?:|www\.|@|\bdoi\b|proceedings|conference on|"
        r"organi[sz]ed as follows|(?:this|next|following|previous|section) section|remainder of|we (?:refer|direct) (?:the )?(?:reader|interested)|for more details|"
        r"(?:user|assistant|human|system|prompt|response|question|answer) ?:|<[a-z/]+>|\.\.\.|…|→|←|\bwe (?:will |shall )?(?:now|next|then|first) (?:address|discuss|describe|turn|"
        r"consider|present|review|examine|explain|introduce|evaluate|look|move|outline)\b", re.I)
MATH = re.compile(r"[=∑∏∫√∈∉∀∃≤≥≠≈∥∂∇⊕⊤∪∩←↦⟨⟩{}|\\^_<>∼]|[\U0001d400-\U0001d7ff]|[α-ωΑ-Ω]")


@lru_cache(50000)
def stem(w):
    """Just enough to see that 'attacks', 'attacked' and 'attacking' are one word."""
    if len(w) < 5 or not w.isalpha():
        return w[:-1] if len(w) == 4 and w.endswith("s") and not w.endswith("ss") else w
    if re.search(r"coders?$", w):       # an encoder is no encoding
        return w.rstrip("s")
    for end, new in (("izations", "iz"), ("ization", "iz"), ("isation", "iz"), ("ations", "at"), ("ation", "at"), ("ionally", "ion"), ("ional", "ion"), ("ies", "y"), ("ied", "y"),
            ("sses", "ss"), ("ings", ""), ("ing", ""), ("edly", ""), ("ers", ""), ("er", ""), ("ed", ""), ("es", ""), ("ly", ""), ("s", ""), ("e", "")):
        if w.endswith(end) and len(w) - len(end) >= 3 and not (end == "s" and w.endswith(("ss", "us", "is"))):
            w = w[:len(w) - len(end)] + new
            break
    return w[:-1] if len(w) > 4 and w[-1] == w[-2] and w[-1] not in "ls" else w


def stems(text):
    return [stem(w) for w in re.findall(r"[^\W_]+", text.lower())]


def line_of(text):
    return f" {' '.join(stems(text))} "


TITLE_RUN = re.compile(r"((?:[A-Z(][\w’'()&/-]*[:,]?\s+|(?:of|and|for|the|in|to|with|on|via)\s+){3,10})(?=[a-z])")


def glued_heading(block, seen):
    """'RAG-Specific Defenses Paraphrasing defense rewrites ...': where a heading ran into the first sentence, the two words at the seam never stand together anywhere else."""
    m = TITLE_RUN.match(block)
    words = m[1].split() if m else []
    for i in range(len(words) - 1, 1, -1):
        a, b = (re.sub(r"[^\w-]", "", w) for w in words[i - 1:i + 1])
        if a and b[:1].isupper() and a[:1].isupper() and not words[i - 1].endswith(",") and seen(f"{a} {b}") <= 1 and seen(a) >= 5:
            return " ".join(words[:i])
    return None


SECTION_NAME = re.compile(r"^(?:\d+\s+)?(?:ABSTRACT|INTRODUCTION|CONCLUSIONS?|DISCUSSION|RESULTS|METHODS?|LIMITATIONS?|BACKGROUND|EVALUATION|EXPERIMENTS?|RELATED WORK|FUTURE WORK|OVERVIEW|"
        r"MOTIVATION|PRELIMINARIES|SUMMARY|Abstract|Introduction|Conclusions?)\s+(?=(?!and\b)[A-Z][\w-]+ [a-z])")


def split(text, seen=None):
    """[(sentence as printed, heading it stands under or None when unchanged)]"""
    out = []
    text = re.sub(r"((?:[a-z]{3}|[)\]])[.!?][”\"]?)\d{1,3}(?:[,\s]+\d{1,2})*\.?(?=\s+(?:[A-Z(]|\d+\.\d+)|\s*$)", r"\1", text)      # "reward.19 They": a footnote mark
    text = re.sub(r"\s\d{1,2}(?=[A-Z][a-z]+ [a-z]{2,})", "\n", text)                    # "... yielding values 4To illustrate": a footnote cut into the text
    text = re.sub(r"(?<=[.!?:”)])\s+(?=\d+\.\d+(?:\.\d+)*\.?\s+[A-Z][\w-]+\s)", "\n", text)
    text = INLINE_HEAD.sub(lambda m: ".\n" if m.string[m.start() - 1].isalnum() else "\n", re.sub(r"(?<=[.:;])\s+[•·▪◦‣❖●]\s+(?=\S)", "\n• ", text))
    for block in text.split("\n"):
        block, head = re.sub(r"[ \t]+", " ", block).strip(), None
        block = SECTION_NAME.sub("", block)
        m = NUMBERED.match(block)
        if not m:
            block = re.sub(r"^(?:\d+(?:\.\d+)+|\d+\.|[A-H](?:\.\d+)+|[IVX]+\.|[A-H]\.)\.?\s+(?=[A-Z][\w-]+\s)", "", block)
            m = CAPS.match(block) or RUN_IN.match(block)
        twice = re.match(r"(\w[\w’'-]*(?: [\w’'-]+){0,3})\s+(?=(?:(?:An?|The)\s+)?\1\b)", block, re.I)          # "Red Teaming Red teaming is ...": the heading, then the text
        if twice and block[0].isupper():
            head, block = twice[1], block[twice.end():]
        elif m and not NOT_HEAD.match(m[1]):
            head, block = m[1].strip(), block[m.end():]
            inner = re.match(r"(.+?)\s+([A-Z][\w-]+):$", head)
            head = f"{inner[1]}: {inner[2]}" if inner else head.strip(" :")
            m = RUN_IN.match(block)
            if m and not NOT_HEAD.match(m[1]):      # "3.1 Encoder and Decoder Stacks Encoder: The encoder is ..."
                head, block = f"{head}: {m[1].strip(' :')}", block[m.end():]
        elif seen and not NOT_HEAD.match(block):
            found = glued_heading(block, seen)
            if found:
                head, block = found, block[len(found):].strip()
        glued = []
        for p in re.split(r"(?<=[.!?])(?=\s)|(?<=[.!?][\"”’)\]])(?=\s)", ABBREV.sub(lambda m: m[0].rstrip() + "\u00a0", block)):
            p = p.strip()
            if p and glued and not re.match(r"(?:\((?:left|right|top|bottom|middle|cent(?:er|re)|[a-h]|[ivx]+)\)\s*)?[\"“‘(\[]?[A-Z0-9•·]", p):      # that dot was inside a sentence
                glued[-1] += " " + p
            elif p:
                glued.append(p)
        for i, p in enumerate(glued):
            m = FORMULA.match(p)
            if m and sum(bool(re.fullmatch(r"[a-z]{3,}[,.;:]?", w)) for w in m[1].split()) <= .34 * len(m[1].split()):
                p = p[m.end():]             # "FFN(x) = max(0, xW1 + b1)W2 + b2 (2) While the ..."
            out.append((p.replace("\u00a0", " "), head if i == 0 else None))
    return out


CITING = r"(?:as )?(?:first )?(?:proposed|introduced|described|studied|shown|presented|developed|suggested|discussed|reported|defined|outlined)"


def polish(raw):
    """One sentence as it should read outside its paper."""
    s = SECTION_NAME.sub("", re.sub(r"^\W*[•·▪◦‣❖●]\s*", "", mend(raw).replace("\u200b", "").replace("\u2011", "-")))
    s = re.sub(r"\b((?:[Ii]n|from|by|of|to|see|[Ff]ollowing|like|with|and|than|as)) (?:\[[\d,;\s–-]+\]|\[[A-Z][^\[\]]{3,90}(?:19|20)\d\d[a-z]?\])",
            lambda m: f"{m[1]} {'other papers' if re.search(r'[,;–]', m[0]) else 'another paper'}", s)
    s = CITE_GROUP.sub("", re.sub(r",? (?:similar|similarly|analogous|analogously|comparable|as|like)(?: to| in)? (?:other papers|another paper)(?=\s*[.;])", "", s))
    s = re.sub(rf",? {CITING} (?:in|by|from)(?=\s*[.;)])", "", re.sub(rf",? {CITING} (?:in|by|from)\s*,", "", s))          # "X, proposed in [41], is ..."
    s = re.sub(r"^As (?:is |was |we )?(?:defined|described|discussed|noted|mentioned|introduced|explained|shown|said) (?:above|below|earlier|before|previously)(?:\s+[\d.]+)?,\s*", "", s)
    s = re.sub(r"^(?:Fundamental|Tractable|Remark|Note|Takeaway|Observation|Finding|Claim|Result|Insight)s?\s*\d*:\s+(?=[A-Z])", "", s)
    s = re.sub(r"^[A-Z][a-z]+ing(?: [\w-]+){1,6}: (?=[A-Z][\w-]+ [a-z])", "", s)      # "Generating attack strings: ..."
    s = re.sub(r"\s*\((?:\d{1,4}\*?(?:[,;]\s*\d{1,4}\*?)+|\d{1,4}\*|[1-9]\d{2,3})\)", "", CITE_NUM.sub("", s))
    s = re.sub(r"(et al\.?|[A-Z][a-z]+ (?:and|&) [A-Z][a-z]+)\s*\((?:19|20)\d\d[a-z]?\)", r"\1", s)
    s = CROSS_CLAUSE.sub("", CROSS_NESTED.sub("", CROSS_REF.sub("", CROSS_OPEN.sub("", s))))
    s = re.sub(r"\b([A-Z][a-z]{3,})to-([A-Z][a-z]+)\b", r"\1-to-\2", re.sub(r"\b([Ss])tate-?of-?the-?art\b", r"\1tate-of-the-art", s))
    s = re.sub(r"\bd[a-z]{1,5}-dimensional ", "", re.sub(r",? to d[a-z]{1,5}(?:, d[a-z]{1,5})*,? and d[a-z]{1,5} dimensions(?:, respectively)?", "", s))
    s = re.sub(r"(?<=[a-z]{4}s) \d{1,2}(?=\.$)|(?<=[A-Za-z]\))\d{1,2}(?=[,.;:]|\s[a-z])", "", s)                     # a footnote number
    m = re.search(r"\s(?:where )?[A-Za-z′’]{1,4}[\w+−-]{0,6}(?:\([^)]{0,20}\))? ?[=:←] ?\S", s)
    if m and len(MATH.findall(s[m.start():])) >= 3 and len(s[:m.start()].split()) >= 8:      # "... on the negative loss x = Π(...)": the words stand without the formula
        s = s[:m.start()].rstrip(" ,:;") + "."
    s = re.sub(r"\s+([,.;:!?)])", r"\1", re.sub(r"\(\s*(?:see|e\.g\.|cf\.?)?[\s,;]*\)", "", s))
    s = re.sub(r"(?<![\w.])1 √(?=\w)", "1/√", re.sub(r"\s+", " ", s)).strip(" ,;·•–-")
    if s and s[-1].isalnum() and re.search(r"[.!?][\"”’)\]]*\s*$", raw):       # "..., as depicted in Figure 2." took its full stop with it
        s += "."
    return s[:1].upper() + s[1:]


def items_of(text):
    """'We name three risks: a ...; b ...; and c ...' -> (what comes before the colon, [a, b, c]), else None."""
    m = re.match(r"(.{15,260}?): (.+;.+;.+)$", text)
    items = [re.sub(r"^(?:and|or) ", "", x.strip(" .")) for x in m[2].split(";")] if m else []
    return (m[1], items) if 3 <= len(items) <= 9 and all(1 < len(x.split()) < 45 for x in items) else None


VALUE = re.compile(r"(?<![\w)])(?:[A-Za-z]|[α-ωϵϕ])[\w]{0,3}\s?=\s?\d[\d.,−-]*\d*(?![\w(])")        # "β1 = 0.9": a setting can be read, a formula cannot


def quality(text):
    """None for something that is no readable sentence, else a small bonus or penalty."""
    words = re.findall(r"[^\W\d_][\w’'-]*", CONNECTIVE.sub("", text))
    n = len(words)
    # the name that stood there was a citation
    if not 4 <= n <= (130 if items_of(text) else 62) or "•" in text or text[-1] not in ".!?\"”’)" or not re.match(r"[\"“‘(]?[A-Z]",
            text) or JUNK.search(text) or re.search(r"\b(?:include[sd]?|see|unlike|extends?|extended|following),? (?:which|who)\b", text):
        return None
    said = re.sub(r"(?i)\bstate.of.the.art\b", "", text)
    sure = VERB.search(said)
    if not sure and not MORE_VERBS.search(said, 1):
        return None
    if "{" in text or re.fullmatch(r"[“\"][^“”\"]+[”\"]\W*", text):         # a title from the reference list, or words nobody is named for
        return None
    bare = VALUE.sub("", text)
    if sum(c.isalpha() or c.isspace() for c in bare) < .84 * len(bare) or len(MATH.findall(bare)) > 2 or text.count("(") != text.count(")"):
        return None
    if sum(w[0].isupper() for w in words) > n * .55 or len(re.findall(r"\b\w\b",
            bare)) > n * .3 or re.search(r"\b(?:to|of|by|in|with|from|and|the|as|is|are|where|that|which|for|on|at|sets?|let|given|follows|following|namely|Eqs?|App|Secs?|Figs?|Tab|"
            r"Alg)[.,:]$|\(Step \d+\)|^As [^,]{3,80}, (?:wherein|where|which|in which|whose)\b", text):
        return None
    # "Our hypothesis is simpler": than what? Nothing to begin an explanation with
    half = re.search(r"\b(?:is|are|was|were) (?:also |much |even |far )?(?:simpler|easier|harder|better|worse|faster|slower|stronger|weaker|larger|smaller|higher|lower)\b(?! (?:to|for|"
            r"when|if|in|on|at|with)\b)(?!.*\bthan\b)", text)
    return (0 if sure else -.4) + (.15 if 10 <= n <= 30 else -.5 if n < 7 else 0 if items_of(text)
            else -.02 * max(0, n - 34)) - .3 * len(MATH.findall(bare)) - .6 * bool(re.search(r"\b(?:above|below|aforementioned|previously|earlier)\b",
            text)) - .8 * (text[-1] == "?") - 1.0 * bool(re.match(r"(?:Figures?|Fig\.|Tables?|Sections?|Appendix|Algorithm|In (?:Figure|Table|Section)) ",
            text)) - .8 * bool(re.match(r"(?:[A-Z][\w’-]+ (?:(?:and|of|the|for|in|&) )?){4}[a-z]", text)) - .04 * len(re.findall(r"\d+(?:\.\d+)?",
            text)) - .08 * text.count("(") - 1.6 * bool(re.search(r"\b(?:We|we|They|they|authors) (?:call|name|term|dub|denote|refer to) ",
            text)) - .12 * len(re.findall(r"\b(?:d(?:model|k|v|ff|h)|[A-Z]{1,3}[a-z]{1,3}\+\w+|[A-Za-z][+−*/]\d|\w+_\w+)\b", text)) - (.9 if re.search(r"[.,;]:|\bin \.|\(\)", text)
            else 0) - .6 * bool(half)


LINK = re.compile(rf"^(?:{ISSUE},|"
        r"(?:Thus|Therefore|Hence|But|And|So|Yet|Also|Then|Consequently),?|(?:However|Moreover|Furthermore|Additionally|In addition|Similarly|Likewise|Nevertheless|Nonetheless|Instead|"
        r"Next|Finally|Lastly|Specifically|In particular|In fact|Indeed|"
        r"Notably|Importantly|Interestingly|Surprisingly|Unfortunately|Fortunately|More (?:precisely|specifically|importantly|generally)|On the (?:other|one) hand|In contrast|By contrast|"
        r"Conversely|Meanwhile|Besides|Again|Still|To (?:this|that) end|"
        r"As a (?:result|consequence)|First(?:ly)?|Second(?:ly)?|Third(?:ly)?|Concretely|Recall that|Of course|Overall|Crucially|Essentially|Intuitively|Formally|Generally),)\s+")


NEXT_POINT = re.compile(r"(?:(?:We|They|It|The \w+(?: \w+)?) also|In addition|Additionally|Furthermore|Moreover|Finally|Lastly|Next)\b")        # it goes on to something else


class Sentence:
    __slots__ = ("raw", "text", "row", "at", "head", "line", "good", "opens", "goes_on", "score", "cover", "home", "since")

    def __init__(self, raw, row, at, head):
        self.since = 9           # how many sentences stand between this one and its heading
        self.raw, self.text, self.row, self.at, self.head = raw, polish(raw), row, at, head
        self.line, self.good = line_of(re.sub(r"[“\"][^“”\"]{28,}[”\"]", " ", self.text)), quality(self.text) if self.text else None
        rest = CONNECTIVE.sub("", self.text)
        turns = re.search(r", (?:however|though|nevertheless|therefore),", self.text)       # "The constraint, however, remains": answers the sentence before
        rest = rest[:1].upper() + rest[1:]
        self.opens = bool(OWN.match(self.text)) or not (LEANS.match(self.text) or POINTS_BACK.match(rest)
                or re.search(r"\b(?:refer to|call|term|denote|name|do) (?:this|these|it|them|so)\b", self.text[:60]))
        if re.search(r"\bto do (?:this|so)\b|\b(?:solve|address|achieve|accomplish|avoid|overcome|do|exploit|fix|handle|study|test) (?:this|these|it)\b|\b(?:this|these|such) (?:approach|"
                r"method|problem|issue|effect|property|result|assumption|idea|strategy|process|function|choice|limitation|behaviou?r)s?\b", rest[:75]) and not OWN.match(self.text):
            self.opens = False
        if self.opens and re.match(r"(?!It\b)(?:[\w’-]+ ){1,4}(?:that )?(?:this|these|those|it|they) (?:is|are|was|were|can|may|has|have|will|would)\b",
                self.text) and not OWN.match(self.text):
            self.opens = False          # "We believe this is ...": whatever "this" is stands in the sentence before
        if re.search(r"\b(?:this|these|those|such) (?!(?:paper|work|study|article|survey|report|thesis|review|section|chapter|way|kinds?|types?|is|are|as|an?|that|was|were|can|may|will|"
                r"has|have|would|could|means|does|do)\b)[a-z-]+", rest[:70]) and not OWN.match(self.text) or re.match(r"(?:We|They|The authors) (?:then|next|also)\b",
                rest) or re.search(r"\ball (?:two|three|four|five|six)\b(?! of)", rest[:90]):
            self.opens = False
        self.opens = self.opens and not turns
        self.goes_on = bool(re.match(r"(?:To (?:this|that) end|To do (?:so|this)|(?:Thus,? |Therefore,? |Hence,? |Then,? |Next,? )?(?:This|These|It|They|Its|Their|Such|That is|"
                r"In other words|Specifically|In particular|For (?:example|instance)|The (?:first|second|former|latter|other|remaining|resulting)))\b",
                self.text)) and not OWN.match(self.text)
        self.score = self.cover = 0.0
        self.home = False           # does it stand in the section that is named like the subject?


def rejoined(rows):
    """The texts of the passages with the sentences put together again that a page break cut in two, and the footnotes that stood between the halves."""
    texts, notes = [r["text"] for r in rows], []
    for i, (a, b) in enumerate(zip(rows, rows[1:])):
        end = re.match(r"\s*(?=[a-z(])(.{3,320}?[.!?])(?=\s|$)", texts[i + 1], re.S)
        if not end or a["doc"] != b["doc"] or a["section"] != b["section"] or b["id"] - a["id"] != 1:
            continue
        note = next((m for m in re.finditer(r"(?<=[\w,;-])\s+\d{1,2}(?=[A-Z][a-z]+ )", texts[i]) if m.start() > len(texts[i]) - 900), None)
        if not note and re.search(r"[.!?:][\"”’)\]]*\s*$", texts[i]):
            continue
        cut = note.start() if note else len(texts[i].rstrip())
        if note:
            notes.append((a, texts[i][note.end():]))
        texts[i], texts[i + 1] = f"{texts[i][:cut]} {end[1]}", texts[i + 1][end.end():]
    return texts, notes


def read(rows, pictures=(), seen=None):
    """All sentences of some passages, in order, each knowing its neighbours by position and the heading above it. Captions explain things too."""
    out, head, last = [], "", None
    for r in pictures:
        for raw, _ in split(r["meta"]["caption"] or ""):
            out.append(Sentence(raw, r, len(out), ""))
            if out[-1].good is not None:
                out[-1].good -= .35
    texts, notes = rejoined(rows)
    for r, text in zip(rows, texts):
        credits = False         # "Equal contribution. Ada designed ..., Ben implemented ...": who did what is no answer to anything
        if last is None or r["doc"] != last["doc"] or r["section"] != last["section"] or r["id"] - last["id"] > 1:
            head = ""
        for raw, h in split(text, seen):
            head = h if h is not None else head
            out.append(Sentence(raw, r, len(out), head))
            credits = credits or bool(re.search(r"equal contribution|contributed equally|listing order|work (?:was )?(?:performed|done) while|correspond(?:ence|ing author)", raw, re.I))
            if credits:
                out[-1].good = None
        last = r
    for r, text in notes:
        out += [Sentence(raw, r, len(out) + i, "") for i, (raw, _) in enumerate(split(text, seen))]
    return out


# ---------------------------------------------------------------- plain words

PLAIN = [(re.compile(rf"\b{a}\b", re.I), b) for a, b in ( ("utili[sz]e", "use"), ("utili[sz]es", "uses"), ("utili[sz]ed", "used"), ("utili[sz]ing", "using"), ("leverage", "use"),
        ("leverages", "uses"), ("leveraged", "used"), ("leveraging", "using"), ("employ", "use"), ("employs", "uses"), ("employed", "used"), ("employing", "using"), ("in order to", "to"),
        ("prior to", "before"), ("due to the fact that", "because"), ("a (?:wide )?variety of", "many"), ("a (?:plethora|myriad|multitude) of", "many"), ("a large number of", "many"),
        ("a number of", "several"), ("the majority of", "most"), ("numerous", "many"), ("eschewing", "leaving out"), ("dispensing with", "doing without"), ("solely", "only"),
        ("novel", "new"), ("whilst", "while"), ("demonstrate", "show"), ("demonstrates", "shows"), ("demonstrated", "showed"), ("exhibit", "show"), ("exhibits", "shows"),
        ("approximately", "about"), ("subsequently", "then"), ("paradigm", "approach"), ("methodology", "method"), ("desiderata", "requirements"), ("in conjunction with", "together with"),
        ("pertaining to", "about"), ("is able to", "can"), ("are able to", "can"), ("necessitates", "requires"), ("elucidate", "explain"), ("via", "through"), ("additionally", "also"),
        ("consequently", "so"), ("henceforth", "from here on"), ("i\\.e\\.,?", "that is,"), ("e\\.g\\.,?", "for example"), ("w\\.r\\.t\\.?", "with respect to"),
        ("state of the art approaches", "leading approaches"), ("commence", "begin"), ("ameliorate", "improve"), ("mitigate", "reduce"), ("mitigates", "reduces"),
        ("mitigating", "reducing"))]
SAYS = (r"(?:propose|present|introduce|show|find|found|use|used|train|trained|evaluate|describe|argue|call|compute|apply|develop|design|compare|observe|demonstrate|consider|study|"
        r"investigate|analy[sz]e|explore|"
        r"report|achieve|obtain|conduct|perform|test|measure|define|hypothesi[sz]e|suspect|believe|chose|choose|scale|add|share|multiply|employ|employed|call|inspect|vary|varied|plan|aim|"
        r"note|identify|"
        r"provide|suggest|conclude|examine|address|focus|make|made|create|build|built|release|collect|select|adopt|follow|extend|estimate|experimented|averaged|set|trained|proposed|"
        r"presented|introduced|"
        r"showed|evaluated|compared|observed|designed|developed|discuss|formali[sz]e|refer|outline|review|survey|highlight|offer|leverage|utili[sz]e|adapt|implement|implemented|reproduce|"
        r"replicate|"
        r"assume|formulate|expand|revise|update|model|treat|start|began|begin|ask|asked|tested|measured|computed|generate|generated|also|then|first|further|now|therefore|thus|"
        r"additionally|next|finally|only|instead|still|simply|"
        r"empirically|specifically|mainly|briefly|explicitly|formally|separately|directly|systematically|do not|did not|have (?:shown|found|presented|proposed|seen|introduced|described|"
        r"developed|argued|\w+ed)|instantiate|run|ran|plot|plotted|visuali[sz]e|"
        r"sample|sampled|prompt|prompted|filter|filtered|label|labell?ed|annotate|annotated|query|queried|optimi[sz]e|leave|split|increase|increased|repeat|repeated|denote|derive|derived|"
        r"prove|proved|illustrate|specify|summari[sz]e|hope|expect|see|saw|get|gave|give|"
        r"fine-?tune|fine-?tuned|applied|took|take|varied|refer|are (?:excited|interested|aware|not aware|grateful|the first|able|unaware)|were able|\w{3,}ed)")
WE = re.compile(rf"\b[Ww]e (?={SAYS}\b)|^We (?!(?:as|tend|often|usually|humans?|all|both)\b)(?=[a-z]+\b)")          # a sentence that begins with "We" is about the authors

NOUNS = (r"(?:models?|methods?|approach(?:es)?|works?|results?|experiments?|papers?|frameworks?|attacks?|defen[sc]es?|benchmarks?|findings?|analys[ie]s|algorithms?|systems?|evaluations?|"
        r"techniques?|"
        r"implementations?|stud(?:y|ies)|training|datasets?|code|contributions?|goals?|hypothes[ie]s|knowledge|setup|settings?|autoencoders?|transformers?|architecture|encoder|decoder|"
        r"metrics?|threat|survey|tests?|"
        r"policy|pipeline|prompts?|technique|estimates?|scores?|dictionar(?:y|ies)|features?|baselines?|procedure|definition|agents?|data|main|key|best|proposed|focus|aim|design|choices?|"
        r"observations?|intuition|claims?|formulation|scheme|strateg(?:y|ies)|measurements?|environments?|tasks?|questions?|theor(?:y|ems?)|proofs?|bounds?|loss|"
        r"objective|networks?|classifiers?|detectors?|judges?|adversary|assumptions?|notions?|taxonomy|recommendations?|discussion|conclusions?|naive|empirical|theoretical|experimental)")
OURS = re.compile(rf"\b[Oo]ur (?=(?:\w+ ){{0,2}}?{NOUNS}\b)")
SHARED = re.compile(r"\b(?:if|when|unless|once|should|can|could|must) we\b|\bwe (?:can|could|should|must|need|may|might|will|want|would|live|know|humans?|are not|all)\b", re.I)


SIMPLER = [(re.compile(rf"\b{a}\b", re.I), b) for a, b in ( ("concatenated", "joined together"), ("concatenates", "joins together"), ("concatenate", "join together"),
        ("concatenation", "joining"), ("yielding", "giving"), ("yields", "gives"), ("yield", "give"), ("inhibits", "prevents"), ("inhibit", "prevent"), ("comprises", "is made up of"),
        ("consists of", "is made up of"), ("consist of", "are made up of"), ("composed of", "made up of"), ("dimensionality", "size"), ("subsequent", "later"), ("preceding", "earlier"),
        ("prior", "earlier"), ("adversary", "attacker"), ("adversaries", "attackers"), ("malicious", "harmful"), ("obtains", "gets"), ("obtain", "get"), ("requires", "needs"),
        ("require", "need"), ("required", "needed"), ("attend to", "look at"), ("attends to", "looks at"), ("attending to", "looking at"), ("additional", "extra"), ("primarily", "mainly"),
        ("predominantly", "mostly"), ("hence", "so"), ("thus", "so"), ("whereas", "while"), ("upon", "on"), ("optimal", "best"), ("detrimental", "harmful"), ("beneficial", "helpful"),
        ("modifies", "changes"), ("modify", "change"), ("modified", "changed"), ("retains", "keeps"), ("retain", "keep"), ("acquire", "get"), ("attain", "reach"), ("constructs", "builds"),
        ("constructed", "built"), ("constructing", "building"), ("indicates", "shows"), ("indicate", "show"), ("assesses", "tests"), ("assess", "test"), ("evaluates", "tests"),
        ("evaluated", "tested"), ("erroneous", "wrong"))]


def plain(text, vocabulary=None):
    """The same statement in simpler words, with 'we' turned into 'the authors' where the authors speak about their own work."""
    s = text
    if vocabulary:
        s = re.sub(r"\b([A-Za-z]{2,})- ([a-z]{2,})\b", lambda m: m[0] if m[2] in ("and", "or", "to") else m[1] + m[2] if vocabulary(m[1] + m[2]) >= 3 else f"{m[1]}-{m[2]}", s)
        s = re.sub(r"\b([A-Z]{2,})- ([A-Z]{2,})\b", lambda m: m[1] + m[2] if vocabulary(m[1] + m[2]) >= 3 else m[0], s)
        s = re.sub(r"\b[a-z]{9,}\b", lambda m: unglue(m[0], vocabulary), s)
    for pat, new in PLAIN:
        s = pat.sub(lambda m: new[0].upper() + new[1:] if m[0][0].isupper() else new, s)
    s = re.sub(r"^(?:Note that|Recall that|It is (?:important|worth) (?:to note|noting) that|To the best of our knowledge, (?:however, )?)\s*", "", s)
    if re.search(r"\bI (?:am|was|have|had|will|would|shall|should|do|did|can|could|cannot|think|believe|propose|call|argue|suggest|say|said|claim|expect|hope|know|want|find|found|mean|"
            r"may|might|must|suspect|assume|wish|see|also|now|then)\b|\b[Mm]y (?!own)", s) and not re.search(r"[“\"]", s):
        return f"The author writes: “{s}”"
    if not SHARED.search(s) or WE.match(s):
        named = [False]

        def who(first, later, m):
            word = later if named[0] else first
            named[0] = True
            return (word[0].upper() + word[1:] if m[0][0].isupper() else word) + " "
        s = re.sub(rf"{WE.pattern}|{OURS.pattern}", lambda m: who("the authors", "they", m) if m[0].lower().startswith("we") else who("the authors’", "their", m), s)
        if named[0]:
            s = re.sub(r"\bours\b", "theirs", re.sub(r"\bof ours\b", "of theirs", s))
            s = re.sub(r"\bus\b", "them", re.sub(r"\bour\b", "their", re.sub(r"\bwe\b", "they", s)))
            if s.startswith("Our ") and "the authors’" in s:          # "Our matrix M is the authors’ dictionary"
                s = "The authors’" + re.sub(r"\bthe authors’", "their", s[3:])
        else:
            s = re.sub(r"\bof ours\b", "of the authors", s)
    else:
        s = OURS.sub(lambda m: "The authors’ " if m[0][0] == "O" else "the authors’ ", s, count=1)
    s = re.sub(r"\ba(?= (?:easy|open|input|output|attack|explain|approach|other)\b)", "an", re.sub(r"\ban(?= (?:new|leading|use|way|method|begin)\b)", "a", s))
    return s[:1].upper() + s[1:]


def unglue(word, vocabulary):
    """'sequencealigned' lost its hyphen at a line break. Only words the library hardly knows are cut, and only into words it knows well."""
    known = vocabulary(word)
    if known > 12:
        return word
    cuts = [(min(vocabulary(word[:i]), vocabulary(word[i:])), i) for i in range(4, len(word) - 3)]
    n, i = max(cuts, default=(0, 0))
    return f"{word[:i]}-{word[i:]}" if n >= (25 if known <= 3 else 60 * known) else word        # one paper may repeat the same broken word


def short_name(title):
    """'AgentDojo: A Dynamic Environment ...' -> 'AgentDojo'"""
    name = title.split(":")[0].strip() if ":" in title and len(title.split(":")[0].split()) <= 7 else title
    if name.isupper() and len(name.split()) > 1:
        name = " ".join(w if i and w in ("and", "of", "in", "for", "with", "from", "by", "the", "to") else w.capitalize() for i, w in enumerate(name.lower().split()))
    words = name.split()
    return name if len(words) <= 11 else " ".join(words[:9]) + " …"


# ---------------------------------------------------------------- what is being asked

SMALL = set("a an and are as at be been but by can could did do does for from had has have how i if in into is it its me more most not of on or our so such than that the their them then "
        "there these they this to "
        "was we were what when where which who whom whose why will with would you your about between each every also any all some just only my mine s t re am while during over under up "
        "out off".split())
FILLER = set("explain describe tell give find show define definition meaning mean means please help know want need understand understandable simple simply simpler simplest simplify "
        "simplified easy easier easiest easily plain plainly word words term terms "
        "language beginner beginners layman dummies kid kids child children clearer shorter longer rephrase reword summary-like bullet bullets sentence sentences "
        "eli5 brief briefly short shortly quick quickly detail details detailed depth deep deeply full fully complete completely clear clearly exactly actually really basically paper "
        "papers pdf pdfs document documents article "
        "study author authors researcher researchers research file text page section chapter library source sources thing things stuff topic concept idea ideas question answer work works "
        "working worked use used uses using "
        "make makes made do doing get gets got say says said talk talks call called happen happens much many step steps way ways type types kind kinds example examples main key important "
        "overall different "
        "hey hi hello yo pls plz thx btw heck hell wat whats wut everything anything something explained explanation explanations explaining intuition intuitively intuitive essentially "
        "confused curious wondering special matter matters meant "
        "take takes took taken come came goes go mention mentions mentioned discuss discusses discussed according behind without necessary useful helpful significance importance "
        "interesting walkthrough intro introduction regarding concerning overall simply just normal regular ordinary usual traditional vanilla "
        "elaborate continue again first here now see look like good well should must may might let lets us one two own there's what's it's evaluate evaluation evaluating review analyse "
        "analyze assess".split())
# How somebody asks, as opposed to what they ask about. These words are taken away before the subject is looked for.
ASPECT = (r"(?:roles?|functions?|jobs?|purposes?|points?|goals?|aims?|objectives?|significance|importance|relevance|value|usefulness|benefits?|advantages?|intuitions?|ideas?|concepts?|"
        r"notions?|motivations?|rationale|reasons?|reasoning|logic|principles?|meanings?|nature|essence|"
        r"structures?|components?|parts?|elements?|pieces|ingredients?|building blocks?|steps?|stages?|phases?|inputs?|outputs?|details?|specifics|basics|fundamentals|uses?|usage|"
        r"applications?|impacts?|effects?|influence|formulas?|equations?|maths?|mathematics|"
        r"mechanisms?|mechanics|workings?|definitions?|explanations?|descriptions?|history|origins?|background|theory|properties|characteristics|features?|pros|cons)")
ASKING = [(re.compile(p, re.I), new) for p,
        new in ( (r"^\W*(?:(?:hey|hi|hello|yo|ok(?:ay)?|so|well|now|u+m+|u+h+|hm+|alright|right|please|pls|plz|btw|actually|quick question|question|pagelvo)\b[\s,:!.-]*)+(?=\w)", " "),
        (r"\b(?:what ?[’']?s|whats|wat(?: is|s)?|wut(?: is|s)?)\b", "what is"), (r"\bhow come\b", "why do"), (r"\bthe (?:heck|hell|devil|deal with)\b", " "),
        (r"\baccording to (?:the |this |that |these )?(?:papers?|authors?|documents?|pdfs?|text|article|study|book|researchers)\b", " "),
        (r"\bin (?:the|this|that|my|our) (?:context|case|setting|situation|field|area|paper|document|pdf|article|study|book|model|architecture)\b", " "),
        (r"\b(?:walk|guide|take|talk|lead|run) (?:me|us) through\b|\bbreak(?:ing)? (?:it |this |that )?down\b|\bgo (?:over|through)\b|\bin a nutshell\b", " "),
        (r"\bi(?: a|[’'])?m (?:a bit |a little |really |so |still |kind of )?(?:confused|lost|stuck|curious|unsure|not sure|wondering|struggling|new to|interested)(?: (?:about|with|on|"
        r"by|in|regarding))?\b", " "),
        (r"\bi (?:really |still |just )?(?:do not|don[’']?t|did not|didn[’']?t|can[’']?t|cannot|can not) (?:really |quite |fully )?(?:understand|get|follow|see|know|grasp)\b", " "),
        (r"\bi(?: wou|[’'])?(?:ld|d)? ?(?:want|wanna|need|like|love)(?: (?:you|to|know|understand|learn|see|hear|get|read|more|about))*\b", " "),
        (r"\bin (?:about |around |under )?(?:\d+|one|two|three|four|five|six|ten|a few|few|a couple of|a single) (?:short |simple |quick |easy |clear )*(?:sentences?|words?|lines?|"
        r"paragraphs?|points?|bullets?|bullet points|minutes?|seconds?|steps?)\b", " "),
        (r"\b(?:short|brief|quick|simple|clear|good|detailed|long|full|complete|proper|easy|better|nice|deep|step.by.step)(?:er|r)? (?:explanations?|descriptions?|summary|overview|"
        r"answers?|definitions?|intro(?:duction)?|versions?|terms|words|language|english|dive)\b", " "),
        (r"\bwho (?:came up with|invented|created|proposed|introduced|developed|discovered|made|built|designed)\b", " "),
        (r"\bwhat (?:would|will|could|does|do) happens? (?:without|if (?:we|they|you|there is|there are) (?:remove|removed|drop|dropped|did not use|do not use|don[’']?t use|"
        r"didn[’']?t use|no))\b", "why do we need"),
        (r"\bhow (?:do|does|did|can|could|would) (?:they |we |you |i |it |one |the authors |the model )?(?:calculate|compute|derive|obtain|determine|implement|perform|make|build|get)\b",
        "how is"), (r"\bwhat (?:sort of |kind of |type of )?problems? (?:does|do|did|is|are) (.+?) (?:solve|solving|solved|address|addressing|tackle|fix|fixing|for|meant to solve)\b",
        r"what is the purpose of \1"), (r"\bwhat (?:goes|comes) (?:into|in|out of|out|from)\b", "what is"),
        (r"^(\W*how (?:is|are|was|were|do|does|did|can|could|would)\b.+?) (?:calculated?|computed?|derived?|obtained?|determined?|implemented?|formed|done|performed?|functions?|"
        r"operates?|happens?|arises?|occurs?|made|built|put together)\W*$", r"\1"),
        (rf"\b(?:the |its |their |an? |some |any |key |main |basic |core |central |overall |underlying |exact |real |actual |general |different )*{ASPECT}(?:(?:,| and|, and| or) (?:the |"
        rf"its )?{ASPECT})* (?:of|behind|for|to|about|in|played by|does)\b(?=\W+\w)", " "))]
REAL = r"(?<!adversarial )(?<!training )(?<!shot )(?<!context )(?<!test )"       # those examples are a subject, not a wish
# first match wins; the words that name the kind are not part of the subject
KINDS = [ ("figure", r"\b(?:fig(?:ure)?|table|algorithm|listing)s?\.?\s*\d+(?:\.\d+)*[a-z]?\b"),
        ("figures", r"\b(?:list|show|which|what|all|every|the)\b.{0,24}\b(?:figures|diagrams|images|pictures|charts|graphs|plots|tables|illustrations)\b"),
        ("figure", r"\b(?:figure|diagram|picture|flow ?charts?|chart|graph|plot|image|schematic|drawing|illustration)\b"),
        ("compare", r"\b(?:compar(?:e|es|ed|ing|ison)|vs\.?|versus|differences?|differ(?:s|ent from)?|distinguish|similarit(?:y|ies)|contrast)\b"),
        ("review",
        r"\bis (?:this|the|that|it|my)\b.{0,24}\b(?:good|bad|solid|sound|valid|reliable|trustworthy|convincing|correct|true|worth reading|any good|strong|weak)\b\W*$|\b(?:evaluate|"
        r"critique|critici[sz]e|assess|judge|review|strengths?|reliable|trustworthy|convincing)\b.{0,40}\b(?:paper|pdf|study|work|article|it|this)\b|\b(?:strengths|"
        r"pros) and (?:weaknesses|cons)\b"), ("summary",
        r"\b(?:summar(?:y|ies|i[sz]e|i[sz]ing)|overview|gist|tl;?dr|takeaways?|in a nutshell|main (?:idea|point|contribution|message|goal|claim)s?|key (?:idea|point|contribution|"
        r"message)s?|contributions?|abstract)\b"
        r"|\bwhat(?:'s| is| are| does| do) (?:this|these|those|the|that|it|they|my|all)\b.{0,30}\babout\b|\b(?:explain|describe|understand|tell me about|walk me through|teach me|"
        r"break down|read|study|analy[sz]e) (?:me )?(?:this|the|that|my) (?:whole |entire |full )?(?:paper|pdf|document|article|book|study|file|report)\b"
        r"|\bwhat (?:does|do|did) (?:this|the) (?:paper|pdf|document|article|book|study|file|report|authors?) (?:do|say|propose|present|show|argue|claim|introduce)\b"),
        ("limits",
        r"\b(?:limits?|limitations?|weakness(?:es)?|drawbacks?|shortcomings?|disadvantages?|downsides?|cons|future (?:work|research|directions?)|open (?:problems?|questions?)|caveats?|"
        r"(?:problems?|issues?|wrong) with)\b"), ("example",
        rf"^\W*(?:an?(?:other)? |some |any |more )?{REAL}examples?\W*(?:please)?\W*$|\b(?:give|show|need|want|got|provide|see|with)\b.{{0,24}}{REAL}\bexamples?\b(?! attack)|"
        rf"{REAL}\bexamples? (?:of|for|where|in which)\b|\bfor (?:example|instance)\?"),
        ("why", r"^\W*(?:but |so |and )?why\b|\b(?:reasons?|purpose|motivation|point|need|advantages?|benefits?) (?:of|for|behind)\b|\bwhy\b"),
        ("count",
        r"\bhow (?:many|much|long|big|large|often|fast|deep|high|far)\b|\bwhat (?:is|was|are|were) the (?:size|number|value|rate|learning rate|cost|length|dimension|percentage|score)\b"),
        ("data",
        r"\b(?:data ?sets?|data|corpus|corpora|benchmarks?)\b.{0,30}\b(?:use[ds]?|using|train(?:ed)?|test(?:ed)?|evaluate[ds]?|collect(?:ed)?)\b|\b(?:which|what) (?:data ?sets?|data|"
        r"corpus|benchmarks?)\b|\b(?:trained|tested|evaluated) on\b"), ("results",
        r"\b(?:results?|findings?|outcomes?|conclusions?|conclude[ds]?|performance|accuracy|achieve[ds]?|perform(?:s|ed)?|bleu|scores?|success rates?|how (?:well|good|accurate|"
        r"effective))\b|\bwhat (?:did|do|does|have)\b.{0,60}\b(?:find|found|discover(?:ed)?|show|learn(?:ed)?|prove)\b"),
        ("ways", r"\bhow (?:can|could|should|to|do i|do we|do you|would you|would i|might)\b|\b(?:ways|methods|techniques|strategies|approaches|defen[sc]es|solutions|mitigations|"
        r"countermeasures) (?:to|for|against)\b|\bprotect\w* .{0,40}\bfrom\b"), ("how",
        r"^\W*(?:and |so |but )?how\b|\bhow (?:do|does|did|is|are|can|could|to|would)\b|\b(?:mechanism|procedure|algorithm|pipeline|workflow|architecture|process|method) (?:of|for|behind|"
        r"in)\b|\bworking of\b"), ("list",
        r"\b(?:what|which|list|name|give)\b.{0,40}\b(?:types|kinds|categories|ways|methods|techniques|approaches|attacks|defen[sc]es|risks|threats|strategies|challenges|applications|uses|"
        r"papers)\b"), ("what",
        r"^\W*(?:and |so |but )?(?:what|who|which|when|where|define|explain|describe|tell|introduce|meaning|definition|teach)\b|\bmean(?:s|ing)?\b|\bdefin(?:e|ition)\b|\bwhat (?:is|are)\b"), ]
KINDS = [(k, re.compile(p, re.I)) for k, p in KINDS]
# what the kind already says, so that it is not looked up as a subject
KIND_WORDS = dict(example="example examples instance illustrate concrete practical show give another",
        figure="fig figure table diagram picture chart graph plot image schematic flowchart flow drawing illustration architecture algorithm listing",
        figures="figure diagram image picture chart graph plot table illustration list",
        compare="compare comparison comparing versus vs difference differ different distinguish similarity similarities contrast better worse",
        review="critique criticize assess judge strength strengths weakness weaknesses pros cons reliable convincing",
        summary="summary summarise summarize overview gist tldr takeaway takeaways nutshell point contribution contributions message goal claim abstract propose present introduce walk "
        "through teach break down read whole entire analyze",
        limits="limit limits limitation limitations weakness weaknesses drawback drawbacks shortcoming shortcomings disadvantage disadvantages downside downsides cons future open "
        "problem problems issue issues caveat caveats wrong", why="reason reasons purpose motivation point need advantage advantages benefit benefits better "
        "exist exists happen happens occur occurs arise arises",
        count="number size long big large often fast deep high far value", data="dataset datasets data set sets corpus benchmark benchmarks trained tested evaluated which",
        results="result results finding findings outcome outcomes conclusion conclusions conclude performance performance achieve achieved perform performs performed score scores found "
        "discover discovered effective accurate did", how="mechanism procedure pipeline workflow process method train",
        ways="ways methods techniques strategies approaches solutions mitigations countermeasures", list="types kinds categories ways methods techniques approaches strategies list name",
        what="introduce teach")
# words nobody writes in a paper, and what papers write instead
LAY = { "chatbot": "assistant llm language_model chat", "chatbots": "assistant llm language_model chat", "hacker": "attacker adversary malicious", "hackers": "attacker adversary malicious",
        "trick": "manipulate fool mislead deceive jailbreak", "tricking": "manipulate fool mislead deceive jailbreak", "tricked": "manipulated fooled misled deceived",
        "lie": "deceive deception dishonest", "lying": "deceive deception dishonest", "cheat": "hack exploit game", "cheating": "hack exploit game", "robots": "agent robot ai_system",
        "protect": "defend defense mitigate prevent protect", "scam": "phishing fraud"}
ALIAS = {"turing test": "imitation game"}       # what a thing is called today, and what its own paper calls it
# everyday words and the words papers use for the same thing
ALSO = { "chatbot": "assistant llm language model", "hacker": "attacker adversary", "hack": "attack", "trick": "manipulate fool attack", "protect": "defend defense mitigate prevent",
        "stop": "prevent defend mitigate", "defend": "defense mitigate prevent protect", "defense": "defend mitigate prevent protect", "danger": "risk harm threat", "dangerous": "risk harm",
        "lie": "deceive deception dishonest", "cheat": "hack exploit deceive", "switched": "shut turned", "switch": "shut turn", "shutdown": "switch off", "robot": "agent ai system",
        "fool": "mislead misclassify deceive", "rnn": "recurrent", "recurrent": "rnn", "resist": "prevent avoid disable", "aligned": "safety alignment", "bias": "unfair discrimination",
        "safe": "safety", "teach": "train", "catastrophic": "extreme", "hard": "difficult challenging challenge", "difficult": "hard challenging challenge", "svm": "support vector",
        "networks": "models layers", "steal": "extract exfiltrate", "leak": "exfiltrate disclose", "malware": "malicious", "jailbreak": "jailbreaking", "optimization": "optimizer",
        "autoencoder": "sae", "dataset": "corpus benchmark"}
THIS = re.compile(r"\b(?:this|the|that|my|uploaded|attached|above) (?:whole |entire |full |uploaded |attached )?(?:papers?|pdf|document|article|book|study|file|report|authors?)\b|"
        r"^\W*(?:summari[sz]e|explain|describe|evaluate|review) (?:it|this|that)\W*$", re.I)
AGAIN = re.compile(r"^\W*(?:and|but|so|ok(?:ay)?|then|what about|how about|why(?: not| so| is that)?\W*$|more|explain (?:more|further|again|it|this|that)|tell me more|go on|continue|"
        r"elaborate|(?:in )?(?:more|simpler|simple)|simplify|(?:an? |give (?:me )?(?:an? )?)examples?\W*$)|\b(?:it|its|they|them|those|these|that|this)\b", re.I)


LIKE_FIVE = re.compile(r"\b(?:like|as if|for|to) (?:i ?[’']?m |i am |i was |i were )?(?:an? )?(?:\d{1,2}|five|six|seven|eight|nine|ten|twelve)(?:[ -]years?[ -]olds?)?(?! ?%)\b(?=\W*$|"
        r"[,.!?]| please)", re.I)
# What people say when an answer was too hard, and when they want to go on. Said on its own, it is about the last question.
NOT_CLEAR = re.compile( r"\b(?:(?:do|did|could|can|would)(?:n[’']?t|[’']?t| not|not) (?:(?:really|quite|fully|still|even) )?(?:understand|get|follow|grasp|see)|"
        r"(?:too|so|very|really|quite|pretty|still) (?:hard|difficult|complex|complicated|technical|abstract|confusing|dense|long|much)(?: (?:to|for) (?:me|understand|follow|read|get))*|"
        r"confus(?:ed|ing)|unclear|not (?:very |so )?clear|(?:more )?clear(?:er|ly)|what (?:do|does|did) (?:you|it|this|that|all (?:this|that)) mean|(?:dumb|water|break) (?:it|this|"
        r"that) down|"
        r"(?:in|with|use) (?:your|other|different|normal|everyday|human|common|regular|plain|simple|simpler|easy|easier) (?:own )?(?:words?|terms|language|english)|in english|"
        r"(?:re-?phrase|reword|re-?explain)|say (?:it|this|that) (?:again|differently|(?:in )?another way)|(?:more )?(?:simpl(?:y|er|e|ify|ified)|eas(?:y|ily|ier))|plain(?:er)?|"
        r"(?:explain|describe|say|put|tell)\b.{0,20}\bbetter|better (?:explanation|answer|version|words)|"
        r"(?:for|to) (?:an? )?(?:beginners?|kids?|child(?:ren)?|laym[ae]n|dummies)|eli5)\b|^\W*(?:huh|what|sorry|pardon|come again)\W*$", re.I)
GO_ON = re.compile(
        r"^\W*(?:(?:and|ok(?:ay)?|yes|please|can you|could you|now),? )*(?:go on|(?:go |dig )?deeper|keep going|carry on|continue|further|next|what more|"
        r"(?:(?:tell|show|give|teach|explain) (?:me )?(?:\w+ )?)?more(?: (?:details?|depth|info(?:rmation)?))?(?: (?:about|on|of) (?:it|this|that))?|"
        r"explain (?:it |this |that )?(?:further|in (?:more|greater) (?:details?|depth))|(?:(?:what|anything|something) else)(?: (?:about|on) (?:it|this|that))?|"
        r"(?:elaborate|expand)(?: (?:more|further))?(?: on (?:it|this|that))?)(?:,? please)?\W*$", re.I)


def follow_up(text):
    """"I don't get it" -> "simply", "keep going" -> "more", None for anything that names a subject or asks something new."""
    if GO_ON.match(text):
        return "more"
    if re.match(r"\W*(?:and |but |so )?(?:is(?! there)|are|was|were|which|who|why|does|how|when|where)\b", text, re.I):
        return None
    rest = NOT_CLEAR.sub(" ", LIKE_FIVE.sub(" ", text.lower()))
    left = [w for w in re.findall(r"[^\W_]{2,}", rest) if w not in SMALL and w not in FILLER
            and w not in ("still", "too", "again", "version", "way", "bit", "little", "sorry", "answer", "explanation", "ve", "ll", "re")]
    return "simply" if len(rest) < len(text) and not left else None


ABOUT = [(k, re.compile(p, re.I)) for k, p in ( ("who",
        r"\bwho (?:wrote|authored|published|are|were|is|was)\b(?!.{0,30}\b(?:attack|model|adversar))|\b(?:list|name|names of|show|give me) (?:me )?(?:all )?(?:the )?authors?\b|"
        r"\bauthors?(?:[’']s?)? names?\b|\bwritten by\b|^\W*(?:the )?authors?\W*$"), ("when",
        r"\bwhen (?:was|were|did)\b.{0,50}\b(?:published|written|released|come out|appear(?:ed)?)\b|\b(?:publication|publishing) (?:date|year)\b|\b(?:what|which) year\b|\bhow old\b"),
        ("where", r"\bwhere (?:was|were|did)\b.{0,50}\b(?:published|appear(?:ed)?|presented)\b|\bwhich (?:journal|conference|venue)\b|\bwhat (?:journal|conference|venue)\b"),
        ("pages", r"\bhow many (?:pages|figures|pictures|images|tables|diagrams)\b|\bhow long (?:is|are) (?:this|the|it|that)\b|\b(?:number of|count the) pages\b"),
        ("title", r"\b(?:title|name) of (?:this|the|that|my) (?:paper|pdf|document|article|book|study)\b|\bwhat(?: is|[’']?s) (?:the|its) title\b|\bwhich paper is this\b"))]
ABOUT_WORDS = set("wrote written write authored author authors writer writers published publish publication publishing date year when old pages page long title name names journal "
        "conference venue released appear appeared presented list who number count figures pictures images tables diagrams give".split())
EQUATION = re.compile(r"\b(?:equations?|eqn?s?\.?|formulas?|expression)\s*(?:number |no\.? ?|#)?\(?(\d+)\)?", re.I)
SECTION = re.compile(r"\b(?:section|chapter|part|§)\s*(\d+(?:\.\d+)*)\b", re.I)


class Shelf:
    """What the explainer needs to know about the library as a whole. Rebuilt when papers come or go."""

    def __init__(self, lib, version):
        self.lib, self.version = lib, version
        self.docs = {d["id"]: d for d in lib.rows("select id,title,pages,domain,added from docs")}
        self.texts = max(1, version[0])
        self._seen, self._topics = {}, {}
        self.long = self._abbreviations()
        self.short = {line_of(v): k for k, v in self.long.items()}

    @classmethod
    def of(cls, lib):
        version = tuple(lib.rows("select count(*) n, coalesce(max(id),0) m from items")[0].values())
        shelf = getattr(lib, "_shelf", None)
        if shelf is None or shelf.version != version:
            shelf = lib._shelf = cls(lib, version)
        return shelf

    def seen(self, word):
        """In how many passages a word occurs."""
        w = word.lower()
        if w not in self._seen:
            self._seen[w] = self.lib.rows("select count(*) n from words where words match ?", f'"{w}"')[0]["n"]
        return self._seen[w]

    def topic(self, word):
        """Whether the papers write about this, or only use the word: it stands in a heading, a caption or a title, or a sentence begins with it."""
        if word not in self._topics:
            name = rf"\b{re.escape(word)}(?:e?s)?\b"
            begins = re.compile(rf"(?:^|[.!?:•]\s+)(?:An? |The |In |AI )?{name}", re.I)
            rows = self.lib.rows("select i.kind, i.section, i.text from words join items i on i.id=words.rowid where words match ?", f'"{word}" *') if re.search(r"\w", word) else []
            self._topics[word] = any(re.search(name, r["section"] or "", re.I) or (re.search(name, (r["text"] or "").split("\n")[0], re.I) if r["kind"] == "figure"
                    else begins.search(r["text"] or "")) for r in rows) or any(re.search(name, d["title"], re.I) for d in self.docs.values())
        return self._topics[word]

    def _abbreviations(self):
        """'reinforcement learning from human feedback (RLHF)' -> {'rlhf': 'reinforcement learning from human feedback'}, learned from the papers."""
        votes, names = Counter(), Counter()
        for r in self.lib.rows("select text from items where kind='text' and text like '%(%'"):
            for m in re.finditer(r"\(([A-Z][A-Za-z]{0,7}[A-Z])s?\)", r["text"]):
                letters, words = m[1].lower(), re.findall(r"[A-Za-z’']+", re.split(r"[.;:,()]", r["text"][max(0, m.start() - 110):m.start()])[-1])
                for n in range(2, min(len(words), len(letters) + 2) + 1):
                    part = [w.lower() for w in words[-n:]]
                    firsts = "".join(w[0] for w in part if w not in SMALL)
                    if part[0] not in SMALL and part[0][0] == letters[0] and _within(firsts, letters) and _within(letters, "".join(part)) and len(firsts) >= len(letters) - 1:
                        votes[letters, " ".join(part)] += 1
                        names[letters, " ".join(part)] += len(letters) == 2 and all(w[0].isupper() for w in words[-n:])
                        break
        out = {}
        for (short, long), n in votes.most_common():
            if len(short) > 2 or names[short, long] < n:        # two capitals after two capitalised words are a person's initials
                out.setdefault(short, long)
        return out


def _within(small, big):
    it = iter(big)
    return all(c in it for c in small)


class Question:
    """What someone wants to know: the kind of answer, the subject, and the papers it is about."""

    def __init__(self, text, shelf, docs=None, before=None):
        given, prior = re.sub(r"\s+", " ", text).strip(), before or {}
        self.again, text, before = follow_up(given) if prior.get("text") else None, given, prior
        if self.again:          # nothing new is asked: the last question is read again, to be told in easier words or further
            text, before = prior["text"], prior.get("on") or {}
            if prior.get("docs") and not prior.get("many") and (not docs or set(prior["docs"]) <= set(docs)):
                docs = prior["docs"]
        self.text, self.shelf, self.note = text, shelf, None
        self.on, self.last = {k: before[k] for k in ("kind", "words", "docs", "many", "figure") if k in before}, prior
        self.docs = [d for d in docs if d in shelf.docs] if docs else None
        self.picture = None         # picture: the one a question about "the left part" is about
        low = self.text.lower()
        for name, old in ALIAS.items():
            if name in low and shelf.seen(name) < 8 <= shelf.seen(old):
                low, self.note = low.replace(name, old), f"The papers call this the “{old}”."
        meant = self.text
        for p, new in ASKING[:5]:
            meant = p.sub(new, meant)
        self.kind = next((k for k, p in KINDS if p.search(meant.strip())), "general")
        if self.kind in ("general", "what",
                "how") and re.search(r"\bwhat (?:would|will|could) happen (?:without|if)\b|\bwhat problems? (?:does|do|did)\b|\b(?:is|are) .+ (?:necessary|needed|required|important|"
                r"useful|essential|helpful|worth it)\b|\bhow important\b|\bwhat(?:[’']?s| is| are) (?:so )?(?:special|great|good|new|cool|interesting|important) (?:about|with|in)\b", meant,
                re.I):
            self.kind = "why"
        if self.kind in ("results", "data", "ways", "list") and re.match(r"\W*(?:what (?:is|are)|define|what does) (?:an? )?[\w-]+(?: mean)?\W*$",
                low) and not re.search(r"\b(?:results?|findings?|outcomes?|performance|conclusions?|data|defen[cs]es|methods|risks|attacks)\b", low):
            self.kind = "what"
        self.number = re.search(r"\b(fig(?:ure)?|table|algorithm|listing)s?\.?\s*(\d+(?:\.\d+)*)", low)
        named = self._named(low)
        if named and not (self.docs and len(self.docs) == 1):
            self.docs = [named] if not self.docs or named in self.docs else self.docs
        self.named = named if self.docs == [named] else None
        if self.kind == "why" and re.match(r"\W*what (?:is|are)\b", low) and " and " in low:
            self.kind = "what"          # "what is X and why ...": the explanation of X includes the reasons
        said, skip = re.findall(r"[^\W_]+(?:-[^\W_]+)*", self._bare(low)), FILLER | set(KIND_WORDS.get(self.kind, "").split())
        words = []
        for i, w in enumerate(said):
            if w in SMALL or (len(w) < 2 and not w.isdigit()):
                continue
            if w in skip or (w.endswith("s") and w[:-1] in skip):       # "examples" says nothing, "adversarial examples" is a thing
                beside = [x for x in said[max(0, i - 1):i] + said[i + 1:i + 2] if x not in SMALL and x not in skip]
                if not any(shelf.seen(f"{a} {b}") >= 25 for x in beside for a, b in [(x, w) if x in said[:i] else (w, x)]):
                    continue
            words.append(w)
        if self.number:
            words = [w for w in words if not re.fullmatch(r"[\d.]+", w)]
        if self.named and self.kind not in ("what", "how", "why", "count", "general"):
            title = set(stems(shelf.docs[named]["title"]))
            words = [w for w in words if not set(stems(w)) <= title]
            if self.kind == "summary" and words:
                self.kind = "what"
        elif self.named and self.kind in ("what", "how", "why", "general"):
            title = short_name(shelf.docs[named]["title"]).lower()
            if len(title.split()) > 2 and title in re.sub(r"\s+", " ", low) and (self.kind == "general"
                    or re.match(r"\W*(?:please |can you )?(?:explain|describe|tell|teach|introduce)", low)):
                self.kind, words = "summary", []       # the whole paper is the subject, not a thing in it
        if self.named and self.kind in ("what",
                "general") and all(w in "measure measures study studies test tests solve solves claim claims find finds propose proposes address addresses show shows investigate "
                "investigates argue argues".split() or set(stems(w)) <= set(stems(shelf.docs[named]["title"])) for w in words):
            self.kind, words = "summary", []
        self.asks = next((k for k, p in ABOUT if p.search(low)), None)
        self.section, self.equation = SECTION.search(low), EQUATION.search(low)
        if self.asks and all(w in ABOUT_WORDS or w in FILLER for w in words) and (named or (self.docs and len(self.docs) == 1) or THIS.search(self.text)
                or re.search(r"\b(?:the authors|it|the title)\b", low)):
            self.kind, words = "about", []
        elif self.section and all(re.fullmatch(r"[\d.]+|section|chapter|part", w) or w in FILLER for w in words):
            self.kind, words = "section", []
        elif self.equation and all(re.fullmatch(r"[\d.]+|equations?|eqn?s?|formulas?|expression", w) or w in FILLER for w in words):
            self.kind, words = "equation", []
        if self.kind == "summary" and words and not (self.docs and 1 < len(self.docs) <= 8):
            self.kind = "what"
        thing = bool(words)
        if (not words or (AGAIN.search(self.text) and len(words) < 3 and not self.number)) and before.get("words") and not THIS.search(self.text):
            if not words:        # "why?", "explain more", "in simpler words"
                self.kind = before.get("kind", "what") if self.kind in ("general", "what") else self.kind
            other = thing and re.match(r"\W*(?:and |but |so |ok(?:ay)?,? )?(?:what about|how about|and)\b", low)
            words = words if other else words + [w for w in before["words"] if w not in words]
            self.note = "Following on from your last question."
        several = self.docs and 1 < len(self.docs) <= 8 and self.kind == "summary" and not thing and not re.search(r"\b(?:this|that) (?:paper|pdf|document|article|book|study|file|report)\b",
                low)
        if not several and (not self.docs or len(self.docs) > 1):
            wide = before.get("many") and words and self.kind not in ("figure", "figures")
            if (THIS.search(self.text) or (before.get("docs") and self.note and not wide)
                    or (not thing and self.kind in ("summary", "review", "limits", "results", "data", "figure", "figures", "how", "why", "about", "section", "equation"))):
                pool = [d for d in (self.docs or shelf.docs)]
                last = [d for d in before.get("docs", []) if d in pool]
                if last:
                    self.docs = last[:1]
                elif pool and (THIS.search(self.text) or not words):
                    self.docs = [max(pool, key=lambda d: shelf.docs[d]["added"] or 0)]
                    self.note = f"You did not name a paper, so this is about the one added last, “{short_name(shelf.docs[self.docs[0]]['title'])}”." if len(pool) > 1 else None
        self.words = list(dict.fromkeys(words))
        if not self.words and self.kind in ("how", "what", "general", "why", "ways", "list", "count") and self.docs and len(self.docs) == 1:
            self.kind = "summary"          # "how does it work?" about a paper: the whole of it
        more = self.again == "more" or (not self.again and self.note and not thing
                and re.search(r"\b(?:more(?! (?:simpl|eas[iy]|clear|plain|basic|slow|understand|accessibl|readabl))|further|else|continue|go on|elaborate|detail)", low))
        self.skip = set(prior.get("told", [])) if more else set()
        if self.skip:
            self.kind, self.note = self.kind if self.again else prior.get("kind", self.kind), "More on your last question, without repeating what I already said."
            if self.kind in ("about", "equation"):
                self.kind = "summary"
        # "β?" after "explain equation 1": the number was in the question before, this one asks for something else
        if not dict(section=self.section, equation=self.equation, about=self.asks).get(self.kind, True):
            self.kind = "what" if self.words or not self.docs else "summary"
        # Whoever asked for easy words keeps getting them while the talk is about the same thing.
        self.simple = bool(self.again == "simply" or (prior.get("simple") and (self.again or (self.note and not thing)) and not re.search(r"\bdetail|\bdepth\b", given, re.I))
                or LIKE_FIVE.search(low)
                or re.search(r"\b(?:simpl\w+|eas(?:y|ily|ier|iest)|plain|beginners?|layman|dummies|kids?|child(?:ren)?|eli5|basic (?:terms|words|english|explanation|version|level))\b", low))
        self.rules, self.defined = None, {}
        self.sides = self._sides(low) if self.kind in ("compare", "why") else None
        self.terms = [self._term(w) for w in self.words]
        self.phrase = " ".join(self.words)
        self.full = self.text if thing or not self.words else f"{self.text} {self.phrase}"          # what is looked up: "why?" alone finds nothing
        self.short = shelf.short.get(line_of(self.phrase)) if len(self.words) > 1 else None
        if self.short:
            self.terms = [(w, forms | {line_of(self.short)}, near) for w, forms, near in self.terms]
        self.pattern = r"[\s-]+".join(re.escape(p) + ("(?:e?s)?" if len(p) > 3 else "s?")
                for p in re.split(r"[\s-]+", re.sub(r"(?<=\w{4})(?<!s)s\b", "", self.phrase))) if self.words else None

    def about(self, terms, words):
        """The same question narrowed to one side of a comparison or to one part of a diagram."""
        q = object.__new__(Question)
        q.__dict__.update(self.__dict__, terms=terms, words=words, phrase=" ".join(words), kind="what", sides=None, rules=None, defined={},
                short=self.shelf.short.get(line_of(" ".join(words))) if len(words) > 1 else None)
        if q.short:
            q.terms = [(w, forms | {line_of(q.short)}, near) for w, forms, near in terms]
        q.pattern = r"[\s-]+".join(re.escape(w) + "(?:e?s)?" for w in re.split(r"[\s-]+", re.sub(r"(?<=\w{4})(?<!s)s\b", "", q.phrase)))
        return q

    def _bare(self, low):
        for p, new in ASKING:
            rest = p.sub(new, low)
            low = rest if len([w for w in re.findall(r"[^\W_]{2,}", rest) if w not in SMALL and w not in FILLER]) else low       # never the last thing that is left
        low = LIKE_FIVE.sub(" ", re.sub(r"[’']s\b", "", low))
        return re.sub(r"\b(fig(?:ure)?|table|algorithm|listing)s?\.?\s*\d+(?:\.\d+)*[a-z]?\b", " ", low)

    def _named(self, low):
        """The paper whose title, or the name in front of its colon, occurs in the question."""
        said = " " + " ".join(re.findall(r"[^\W_]+", low)) + " "
        best = (0, None)
        for d in self.shelf.docs.values():
            full = [w for w in re.findall(r"[^\W_]+", d["title"].lower())]
            head = [w for w in re.findall(r"[^\W_]+", d["title"].split(":")[0].lower())] if ":" in d["title"] else full
            for words in (full, head):
                words = words[1:] if words and words[0] in ("the", "a", "an") else words
                coined = len(words) == 1 and re.search(r"[a-z][A-Z]|[A-Z]{6}", d["title"].split(":")[0])      # AgentDojo, INJECAGENT
                # "What is AI alignment?" is no question about one survey
                thing = len(words) == 2 and self.kind in ("what", "general", "how", "why") and self.shelf.seen(" ".join(words)) >= 25
                if words and f" {' '.join(words)} " in said and (len(words) > 2 or coined or (len(words) == 2 and words is not full and not thing)):
                    best = max(best, (len(words), d["id"]))
        return best[1]

    def _sides(self, low):
        m = (re.search(r"(?:difference|differences|comparison|similarit(?:y|ies)|distinguish|distinction) (?:between |of )?(.+?) (?:and|vs\.?|versus|from) (.+)", low)
                or re.search(r"compar(?:e|ing) (.+?) (?:and|with|to|vs\.?|versus|against) (.+)", low)
                or re.search(r"\b(?:us(?:e|es|ed|ing)|cho(?:ose|se|osing)|prefer\w*|pick\w*|need|ha(?:ve|s)|rel(?:y|ies) on|replaced? (?:it )?with) (.+?) (?:instead of|rather than|"
                r"in place of|and not|over) (.+)", low) or re.search(r"(.+?) (?:vs\.?|versus) (.+)", low)
                or re.search(r"(?:is|are|does|do|why) (.+?) (?:is |are )?(?:better|worse|faster|slower|safer|stronger|different|differ|harder|easier|cheaper)\w* (?:than|from|to) (.+)", low))
        if not m:
            return None
        sides = [[w for w in re.findall(r"[^\W_]+(?:-[^\W_]+)*", x) if w not in SMALL and w not in FILLER and w not in KIND_WORDS["compare"].split()] for x in m.groups()]
        return sides if all(sides) else None

    def _term(self, word):
        """(weight, sure forms, similar words): rare words weigh more, abbreviations count as what they stand for."""
        if word in LAY:
            return (2.0, {line_of(w) for w in LAY[word].split()}, set())
        forms, n = {line_of(word)}, self.shelf.seen(word)
        if word in self.shelf.long:
            forms.add(line_of(self.shelf.long[word]))
        elif word.endswith("s") and word[:-1] in self.shelf.long:
            forms.add(line_of(self.shelf.long[word[:-1]]))
        near = {line_of(w) for w in ALSO.get(word, ALSO.get(re.sub(r"s$", "", word), ALSO.get(re.sub(r"ing$|ed$", "", word), ""))).split()}
        return (1 + max(0, 6 - (n + 1) ** .5 / 3) / 2 if n else 4.0, forms, near)

    def cover(self, line, terms=None):
        """Which share of the subject a line of stems talks about, rare words counting more."""
        terms = self.terms if terms is None else terms
        whole = sum(t[0] for t in terms)
        return sum(w if any(f in line for f in forms) else .7 * w if any(f in line for f in near) else 0 for w, forms, near in terms) / whole if whole else 1.0


# ---------------------------------------------------------------- choosing what to say

SIGN = {k: re.compile(p, re.I) for k,
        p in dict( how=r"\bconsists? of\b|\bcomposed of\b|\bcompris\w+|\bworks? by\b|\bby (?:\w+ )?\w+ing\b|\bfirst(?:ly)?\b|\bthen\b|\bnext\b|\bsteps?\b|\bstages?\b|\bphases?\b|"
        r"\bus(?:es?|ing)\b|\bcompute[sd]?\b|\bappl(?:y|ies|ied)\b|\bmaps?\b|\bmapping\b|"
        r"\btakes?\b|\bgiven\b|\btrain(?:s|ed)?\b|\bgenerat\w+|\bcombin\w+|\bbased on\b|\brel(?:y|ies|ying)\b|\bfollow(?:s|ed by)\b|\binputs?\b|\boutputs?\b|\biterat\w+|\bprocedure\b|"
        r"\bprocess\b|\binject\w*|\bcraft\w*|\bretriev\w+|\bselect\w*",
        why=r"\bbecause\b|(?<!have )(?<!has )(?<!ever )\bsince\b(?! (?:then|\d|the \d))|\bdue to\b|\bso that\b|\bin order\b|\ballow(?:s|ing)?\b|\benabl\w+|\bto (?:prevent|avoid|"
        r"counteract|reduce|ensure|improve|make|help|preserve|facilitate)\b|\breasons?\b|\bmotivat\w+|\badvantages?\b|\bbenefits?\b|\btherefore\b|\bthus\b|"
        r"\bimportant\b|\bcrucial\b|\bleads? to\b|\bcaus(?:e|es|ing)\b|\bhelps?\b|\bmakes? it\b|\bwhereas\b|\bincentive\w*|\bhypothesi\w+|\bsuspect\b|\bin contrast\b|\bfaster\b|"
        r"\bmore (?:\w+ )?(?:efficient|parallel\w+)\b",
        result=r"\bachiev\w+|\boutperform\w*|\bsurpass\w*|\bexceed\w*|\bstate.of.the.art\b|\bimprov\w+|\b(?:better|best(?! of)|higher|highest|lower|lowest|superior)\b|"
        r"\breduc\w+ .{0,40}(?:by|to|from)\b|\baccura\w+|\b(?:we|authors|they) (?:find|found|show|observe|demonstrate)\b|\bresults\b|"
        r"\bsignificant\w*|\b\d+(?:\.\d+)? ?(?:%|percent)|\bscores?\b|\brates?\b",
        limit=r"\blimitations?\b|\bdrawbacks?\b|\bweakness\w*|\bshortcoming\w*|\bfuture (?:work|research)\b|\bopen (?:problem|question|challenge)s?\b|\bat the cost\b|\btrade-?offs?\b|"
        r"\bplan to\b|\bresearch goals?\b|\bbeyond the scope\b|\bnot (?:yet|necessarily|always|clear|able|guarantee\w*)\b|"
        r"\bunclear\b|\bremains? (?:\w+ )?(?:open|unclear|unsolved|difficult|a challenge|challenging|an open|to be)\b|\bfails? to\b|\bcannot\b|\bonly (?:consider|evaluate|focus|test|"
        r"study|cover)\w*|\bdo(?:es)? not (?:\w+ )?(?:address|consider|cover|guarantee|provide|account|generalize|work|scale|evaluate|test)\b|"
        r"\binsufficient\b|\bchalleng(?:e|es|ing)\b|\bhurts?\b|\breduced (?:effective )?resolution\b|\bcomes? at\b|\bsuffers?\b|\bleave .{0,40}\bfuture\b|\bwe (?:did|do) not\b",
        data=r"\bdata ?sets?\b|\bcorp(?:us|ora)\b|\bbenchmarks?\b|\btrained (?:\w+ ){0,3}on\b|\bevaluat\w+ (?:\w+ ){0,4}on\b|\btested (?:\w+ ){0,3}on\b|\bsentence pairs\b|"
        r"\btraining (?:set|data)\b|\btest (?:set|cases)\b|\bquestions\b|\bparticipants\b|\bsamples\b|\bbehaviors\b",
        problem=r"\bhowever\b|\bchalleng\w+|\bproblems?\b|\bdifficult\w*|\black(?:s|ing)?\b|\blimited\b|\bfail\w*|\brisks?\b|\bthreat\w*|\bvulnerab\w+|\bunfortunately\b|\bremains?\b|"
        r"\bconcerns?\b|\bcostly\b|\bexpensive\b|\bprecludes?\b|\bconstraints?\b|\bgap\b|\bunclear\b|\bharm\w*|\bbased on complex\b|\bdespite\b",
        did=r"\bthis (?:paper|work|study|article|survey|report)\b|\b[Ww]e (?:\w+ )?(?:propose|present|introduce|develop|describe|study|investigate|argue|examine|explore|survey|review|"
        r"design|analy[sz]e|formali[sz]e|provide|offer|address|identify|outline|consider|create|build|construct|conduct|release)\b",
        example=r"^(?:for (?:example|instance)|imagine|suppose|consider (?:a|an|the)|as an example)\b|\b(?:an|one|another) example (?:of|is)\b",
        ways=r"\bdefen[sd]\w*|\bdefen[cs]es?\b|\bmitigat\w+|\bprevent\w*|\bdetect\w*|\bfilter\w*|\bsaniti[sz]\w+|\bisolat\w+|\brestrict\w*|\bseparat\w+|\bshould\b|\brecommend\w*|"
        r"\bstrateg\w+|\btechniques?\b|\binclud(?:e|es|ing)\b|\bby (?:\w+ )?\w+ing\b|\bprotect\w*|"
        r"\bmonitor\w*|\brequir\w+|\bensur\w+|\breduc\w+|\bcombin\w+|\bparaphras\w+|\bdelimit\w+|\bvalidat\w+",
        care=r"\blimitations?\b|\bdrawbacks?\b|\bat the cost\b|\btrade-?offs?\b|\bcannot\b|\bfails? (?:to|at|when)\b|^However\b|, but\b|\bonly (?:if|when|work|appl)\w*|\bunless\b|"
        r"\bexpensive\b|\bcostly\b|\bvulnerable\b|\bhurts?\b|\bdegrad\w+|\bworse\b|\bchalleng\w+|"
        r"\bdo(?:es)? not\b|\binsufficient\b|\bunclear\b|\bdifficult\b|\bsuffers?\b|\bfalse positives\b|\brisks?\b",
        found=r"\boutperform\w*|\bachiev\w+ (?:[\w-]+ ){0,4}(?:\d|state|better|higher|highest|comparable|superior)|\b(?:new|establish\w*) (?:\w+ ){0,3}state.of.the.art\b|"
        r"\d+(?:\.\d+)? ?(?:%|percent)|\b(?:we|results?|experiments?|authors|findings?|evaluations?|analysis) (?:\w+ ){0,2}(?:show|find|found|demonstrate|observe|suggest|indicate|reveal|"
        r"confirm)\w*|\bimprov\w+ .{0,40}\bby\b|\baccuracy of\b|\bsurpass\w*", own=r"\b(?:we|our|ours|this (?:paper|work|study|survey|review|approach|method)|the authors)\b",
        compare=r"\bwhereas\b|\bwhile\b|\bunlike\b|\bthan\b|\bcompared (?:to|with)\b|\bin contrast\b|\bdiffer\w*|\bboth\b|\bsimilar\w*|\brather than\b|\binstead of\b|\bexcept\b|"
        r"\bon the other hand\b").items()}
ZONES = [(z, re.compile(p, re.I)) for z, p in dict(back=r"acknowledg|references|checklist|ethic|societal|disclosure|reproducib|license|author",
        related=r"related|prior work|literature|existing|previous|background|preliminar", abstract=r"^\W*(?:abstract|summary|executive summary)",
        end=r"conclu|discussion|future|limitation|open problem", intro=r"introduction|overview|motivation", results=r"result|experiment|evaluat|finding|performance|ablation",
        method=r"method|approach|design|architecture|framework|algorithm|training|attack|defen[sc]e|model", glossary=r"glossary|key (?:information|terms)|definition|terminology").items()]
LIKES = dict(what=dict(abstract=.2, intro=.2, glossary=.9, method=.15), how=dict(method=.35, abstract=.3, intro=.15), why=dict(intro=.2, method=.2, results=.1, end=.1),
        results=dict(abstract=.8, results=.5, end=.45), limits=dict(end=.8), data=dict(results=.4, method=.2), summary=dict(abstract=1.2, intro=.5, end=.4), list=dict(abstract=.2, intro=.3))
NOT_DEFINED = (r"(?!(?:also|not|often|widely|commonly|typically|generally|usually|more|most|very|used|shown|known to|found|trained|evaluated|important|common|still|already|now|only|both|"
        r"particularly|especially|likely|highly|able|being|required|needed|necessary|available|based|given|currently|further|therefore|thus|so|too|less|at|in|on|"
        r"somewhat|quite|rather|fairly|slightly|much|far|even|relatively|extremely|nearly|almost|always|never|sometimes|frequently|rarely|equally|similar|similarly|roughly|about|then|"
        r"here|there|better|worse|easier|harder|larger|smaller)\b)")


def zone(section):
    return next((z for z, p in ZONES if p.search(section or "")), "")


COUNTED = re.compile(r"\b(?:two|three|four|five|six|several|following|some|a few) (?:[\w-]+ ){0,3}[\w-]+(?:\s*\([^)]*\))?[.:]$", re.I)
POINT = re.compile(r"(?:One|Another|A (?:second|third|fourth|fifth|final|last)|The (?:first|second|third|fourth|fifth|final|last|other)|First(?:ly)?|Second(?:ly)?|Third(?:ly)?|"
        r"Fourth(?:ly)?|Fifth(?:ly)?|Finally|Lastly|\(?[1-6a-f][.)])\b,?")


GENERIC = "AI|ML|LLM|NLP|LM|deep|neural|machine|general-purpose"
# words that can stand in front of a name without making it the name of something else
BESIDE = SMALL | set("define defines defined call calls called term terms termed known dub dubbed named name introduce introduces propose proposes present presents use uses using used "
        "train trains "
        "develop describe describes new so-called various many most such simple standard typical larger recent argue argues argued said both adds include includes employ apply add via "
        "ai ml llm llms nlp lm deep neural machine general general-purpose".split())
PRAISE = re.compile(r"(?:an?|the|one of (?:the|our)|another|among the)\s+(?:(?:very|most|more|highly|particularly|relatively|increasingly)\s+)*(?:key|crucial|critical|important|major|"
        r"main|central|"
        r"core|common|popular|promising|powerful|natural|useful|valuable|vital|essential|fundamental|challenging|difficult|hard|open|active|growing|serious|significant|necessary|"
        r"long-?standing|well-known|good|great|big|real|notable|prominent)\b(?:[\s,]+(?:and\s+)?[\w-]+){0,3}?\s+(?:component|part|step|challenge|problem|issue|area|concern|aspect|topic|"
        r"question|" r"tool|element|factor|ingredient|role|goal|direction|obstacle|requirement|property|consideration|option|choice|target|example|threat|risk|way)s?\b", re.I)
ALONE = re.compile(r"(?:In addition,? |Additionally,? |Finally,? |Then,? )?(?:We|The \w+(?: \w+)?) (?:also|then|next|first|finally) ")


class Evidence:
    """The sentences that could answer the question, scored, and handed out one part of the answer at a time."""

    def __init__(self, q, sentences, rank=None, meaning=None):
        self.q, self.all, self.told = q, sentences, []
        likes, phrase, since, last = LIKES.get(q.kind, {}), line_of(q.phrase) if q.words else None, 0, None
        # The thing a paper proposes is what its method section is about, even where the name is not repeated.
        own_topic = self.own_topic = {s.row["doc"] for s in sentences if q.words and s.good is not None and zone(s.row["section"]) in ("abstract", "intro") and SIGN["did"].search(s.text)
                and q.cover(s.line) > .9 and self.defines(s) >= .6}
        asked, explains = " ".join(re.findall(r"[^\W_]+", q.text.lower())), q.kind in ("what", "general", "how", "why")
        for s in sentences:
            if s.good is not None and len(asked) > 14 and asked in " ".join(re.findall(r"[^\W_]+", s.text.lower())):
                s.good, s.line = None, " "          # it quotes the question as an example, it does not answer it
            if s.raw in q.skip:
                s.good = None
            since = since + 1 if last is not None and last.head == s.head and last.row["doc"] == s.row["doc"] else 0
            last, s.since = s, since
            if s.good is None:
                continue
            own, above = q.cover(s.line), q.cover(line_of(s.head)) if s.head and q.words else 0
            # "We used the Adam optimizer", in the section "Training"
            around = q.cover(f"{s.line}{line_of(s.head or '')}{line_of(s.row['section'] or '')}") if q.words and .45 <= own < .9 else 0
            before = q.cover(sentences[s.at - 1].line) if not s.opens and s.at and not NEXT_POINT.match(s.text) and sentences[s.at - 1].row["doc"] == s.row["doc"] and q.words else 0
            entry = re.match(r"([A-Z][\w’'-]*(?: [\w’'()-]+){0,6}?): [A-Z]", s.text)
            if entry and phrase and phrase not in s.line and zone(s.row["section"]) == "glossary" and q.cover(line_of(entry[1])) < .9:
                s.good = None           # the glossary explains another word there
                continue
            reasons = q.kind == "why" and q.words and re.search(r"\bwhy\b|motivation|rationale|\b(?:advantage|benefit|reason)s?\b", f"{s.row['section']} {s.head}",
                    re.I) and any(q.cover(line_of(f"{s.row['section']} {s.head}"), [term]) >= 1 for term in q.terms)
            if q.pattern and explains and zone(s.row["section"]) == "glossary" and entry and self.defines(s) < .8:
                s.good = None           # "Deceptive alignment: ..." when the question is about alignment
                continue
            z, s.home = zone(s.row["section"]), bool(phrase and s.head) and line_of(s.head.split(": ")[-1]) == phrase
            s.cover = max(own, .9 * around, .95 * s.home, .9 * bool(reasons), .85 * above, .75 * before, .72 if z == "method" and s.row["doc"] in own_topic
                    and q.kind in ("how", "what", "general") else 0)
            s.score = 3 * s.cover + (.9 if phrase and len(q.words) > 1 and phrase in s.line else 0) + (.5 + max(0, .6 - .2 * since) if above > .8 else 0) + .8 * (s.home
                    and since < 5) + .9 * bool(reasons) + s.good + likes.get(z, 0) - dict(back=1.5, related=.35).get(z, 0) + .8 * (rank or {}).get(s.row["id"], 0)
            if q.pattern and q.kind != "compare" and re.search(rf"\bthan (?:[\w-]+ ){{0,3}}{q.pattern}", s.text, re.I):
                s.score -= .8
            if explains and q.pattern and len(q.words) == 1 and not (q.docs and len(q.docs) == 1):
                said = list(re.finditer(q.pattern, s.text, re.I))
                if said and all(self._itself(s.text, m.start(), m.end()) < 1 for m in said):
                    s.score -= .9
            if q.simple:
                s.score -= .02 * max(0, len(s.text.split()) - 22)
        if meaning and q.words:         # Pagelvo's own network says which of the best ones are closest in meaning to the question
            top = sorted((s for s in sentences if s.good is not None and s.cover > .3), key=lambda s: -s.score)[:64]
            if len(top) > 4:
                sims = meaning(q.full, [s.text for s in top])
                mid, wide = sum(sims) / len(sims), max(1e-6, max(sims) - min(sims))
                for s, sim in zip(top, sims):
                    s.score += .8 * (sim - mid) / wide

    def _rules(self):
        """(value, pattern) for the ways in which papers say what something is, the clearest first. The thing itself stands in the group x."""
        q = self.q
        if q.rules is None:
            one = q.words[0] if len(q.words) == 1 else ""
            names = [q.pattern] + ([rf"(?-i:{q.short.upper()}s?)"] if q.short else []) + ([r"[\s-]+".join(map(re.escape, re.sub(r"(?<=[^s])s$", "", q.shelf.long[one]).split())) + "s?"]
                    if one in q.shelf.long else [])
            names += [re.escape(re.sub(r"(?<!s)s$", "", one)) + "ing"] if len(one) > 5 and not one.endswith("ing") else []         # "What is a jailbreak?" "Jailbreaking: ..."
            x, quote = rf"(?P<x>{'|'.join(names)})(?:\s*\([^)]*\))?", "[“‘”’\"']?"
            begin = rf"^{quote}(?:(?:an?|the|in)\s+)?" + (rf"(?:(?:{GENERIC})\s+)?" if one else "") + quote + x + quote
            kind = r"(?:\s+(?:function|mechanism|attack|system|method|problem|model|technique|learning|setting|approach)s?)?(?:,[^.]{0,80}?,)?"
            # a name in quotation marks is being introduced
            q.rules = [(value, re.compile(p, re.I)) for value, p in ( (1.2, rf"^{quote}{x}{quote}\s*[:–—]\s+(?P<entry>\S.*)"),
                    (1.0, rf"{begin}{kind}\s+(?:is|are)\s+{NOT_DEFINED}(?P<what>.+)"),
                    (1.0,
                    rf"{begin}{kind}\s+(?:refers?\s+to|means?\s|describes?\s|denotes?\s|consists?\s+of|(?:can|may)\s+be\s+(?:described|defined|seen|viewed|thought\s+of)|(?:is|"
                    rf"are)\s+defined|" r"(?:occurs?|happens?|arises?)\s+when|involves?\s)"),
                    (1.0, rf"{begin}\s+(?:provides?|offers?|gives?)\s+(?:an?\s+)?(?:[\w-]+\s+){{0,4}}(?:approach|method|way|technique|framework|tool|means)\s+(?:for|to|of)\b"),
                    (1.0, rf"\bdefine[sd]?\s+(?:(?:an?|the)\s+)?{quote}{x}{quote}\s+(?:as|to be|to mean)\b"), (.95, rf"{x}\s*(?:—|–| - |, i\.e\.,?|, that is,?)\s*(?:an?\s|the\s|[a-z]+s\s)"),
                    (.75, rf"\b(?:argue[sd]?|show[sn]?|said|note[sd]?|believe[sd]?|suggest(?:s|ed)?) that {quote}{x}{quote} (?:is|are) (?:an?|the) "),
                    (.9, rf"{begin}(?:\s+(?:research|work))?\s+(?:(?:aims?|seeks?|tries|try|attempts?)\s+to|is\s+(?:about|concerned\s+with))\b"),
                    (.85, rf"\b(?:call|called|term|termed|known as|refer(?:red|s)? to (?:\w+ ){{0,4}}as|dub(?:bed)?|named)\s(?:(?!our\b)[\w’'-]+\s){{0,3}}{quote}{x}"),
                    (.85, rf"{x},\s+(?:an?\s|the\s|or\s|where\b|in which\b|when\b|which (?:(?:is|are) {NOT_DEFINED}|(?:refers?|means?|describes?|occurs?|happens?)\b))"),
                    (.85, rf"{x}(?: (?:to|on|against|for|in|of) [\w-]+(?: [\w-]+)?)?,? (?:where|in which|whereby) (?:an? |the |one |some |\w+ )?\w+"),
                    (.8, rf"\b(?:which|that|this) (?:is|are) (?:\w+ )?(?-i:(?![A-Z][a-z])){x}"),
                    (.8, rf"\b(?:adds?|uses?|introduces?|includes?|employs?|apply) (?:\w+ ){{0,2}}[“‘\"']{x}[”’\"']"),
                    (.8, rf"{x} (?:is|are) (?:trained|used|designed|built|meant|made|intended|needed|added) to\b"),
                    (.6,
                    rf"\b(?:introduce|propose|present|develop|describe|define)\b(?P<made>[^.]{{0,50}}){x}(?! (?:framework|algorithm|method|objective|paradigm|scheme|variant|technique|"
                    rf"approach|" r"strateg)\w*)"), (.6, rf"\b(?:use|uses|using|train|trains|training) (?:(?:an?|the|our|this|such) )?{x} (?:to|for|that|which|as)\b"),
                    (.6, rf"{x} (?:that|which) (?:can|is|are|takes?|gives?|scores?|assigns?|predicts?|tells?|decides?)\b"),
                    (.5, rf"{x} (?:is|are) (?:trained|used|designed|built|meant|made|intended) (?:on|for|by|with|as)\b"),
                    (.45, rf"{begin}(?:\s+\w+)?\s+(?:is|are|allows?|enables?|aims?|uses?|takes?|seeks?|exploits?|works?|attempts?|tries|try|trains?|occurs?|performs?|has|have)\b"))]
        return q.rules

    def defines(self, s):
        """How clearly a sentence says what the subject is."""
        if not self.q.pattern:
            return 0
        done, t, best = self.q.defined, s.text, 0
        if t in done:
            return done[t]
        if s.home and s.since == 0 and zone(s.row["section"]) == "glossary":          # the name is the heading, the text begins with what it is
            done[t] = 1.2
            return 1.2
        for value, p in self._rules():
            m = p.search(t) if value > best else None
            if not m:
                continue
            what = m.groupdict()
            if what.get("entry"):
                rest = what["entry"]
                value = value if zone(s.row["section"]) == "glossary" else .3 if re.match(rf"(?:an?|the)\s+{self.q.pattern}\b", rest, re.I) else .8 if re.match(
                        r"(?:an?|the|any|when|where)\b", rest, re.I) else .6
            elif what.get("what"):
                rest = what["what"]
                first = re.match(r"([\w-]+)(?:\s+([\w-]+))?", rest)
                praise = PRAISE.match(rest)
                if praise and not re.match(r"[\s,]*(?:in which|where|that|which|whereby|when)\b", rest[praise.end():]):
                    value = .3          # "a key component of ...": how important it is, not what it is
                # "standardised tests used to ..."
                elif first and not re.match(r"(?:an?|the|any|one|what|when|those|composed|comprised|made|defined|described|characteri[sz]ed|understood)$", first[1],
                        re.I) and re.search( r"(?:able|ible|ful|ous|ive|less|ed|ing|al|ant|ent|ly|er)$", first[1]) and not re.search(r"(?:s|tion|ity|ment|ness)$", first[2]
                        or "") and not re.match( r"(?:(?!(?:to|for|by|in|on|at|with|as|and|from)\b)[\w-]+,? ){2,7}(?:used|that|which|designed|intended|meant|where|in which|trained|"
                        r"capable)\b", rest):
                    value = .4
            elif what.get("made") and re.search(r"[A-Z]", what["made"][1:]) and re.search(r", (?:an?|the) ", what["made"]) and not re.search(
                    r"\b(?:where|which|that|by|in which)\b", t[m.end("x"):]) and not re.search(r"[A-Z]", self.q.phrase):
                value = .3          # it names one X, it does not say what X is
            best = max(best, value * self._itself(t, m.start("x"), m.end("x")))
        done[t] = best
        return best

    def _itself(self, t, start, end):
        """1 when the words found are the subject itself, less when they are part of another name: "instrumental alignment" is not what "alignment" is."""
        if t[end:end + 1] == "-":            # "scheming-related"
            return .3
        behind = re.match(r"\s+([A-Za-z][\w-]*)", t[end:]) if "-" in self.q.phrase and len(self.q.words) == 1 else None
        if behind and behind[1].lower() not in SMALL and not VERB.match(behind[1]):
            return .5
        front = re.search(r"([^\W_][\w’'-]*)[\s-]+[“‘\"']?$", t[:start])
        if not front or front[1].lower() in BESIDE or front[1].lower() in self.q.words:
            return 1
        return .35 if len(self.q.words) == 1 else .75

    def points(self, s, most=6):
        """The sentences after this one that count up what it announces: "... three reasons. First, ... Second, ..."."""
        out, n = [], self.next(s)
        if not COUNTED.search(s.text):
            return out
        while n is not None and len(out) < most and (POINT.match(n.text) or (out and not n.opens)) and len(n.text.split()) < 60 and n not in self.told:
            out.append(n)
            n = self.next(n)
        while out and not POINT.match(out[-1].text):       # what leans on the last point only if another point follows
            out.pop()
        return out if len(out) > 1 else []

    def _again(self, s):
        words = {w for w in s.line.split() if w not in SMALL}
        for t in self.told:
            other = {w for w in t.line.split() if w not in SMALL}
            if len(words & other) > .6 * min(len(words), len(other)):
                return True
        return False

    def next(self, s):
        """The sentence that continues this one, if it can be read."""
        n = self.all[s.at + 1] if s.at + 1 < len(self.all) else None
        return n if n and n.good is not None and n.row["doc"] == s.row["doc"] and n.row["page"] - s.row["page"] < 2 and n.head == s.head else None

    def pick(self, value=lambda s: 0, n=2, need=.5, floor=0.0, run=1, docs=None, long=46, order=True, near=None, lists=False, loose=False):
        """Up to n sentences for one part of the answer: the best one with what leads up to it and what continues it, then the next best.
        `near` is a sentence already told: what follows it in the paper is the natural way to go on."""
        def worth(s):
            step = s.at - near.at if near is not None and s.row["doc"] == near.row["doc"] else 0
            return s.score + value(s) + (max(0, 1.1 - .12 * step) if 0 < step < 10 else 0)
        pool = sorted(((worth(s), -s.at, s) for s in self.all if s.good is not None and s.cover >= need and (not docs or s.row["doc"] in docs)
                and (len(CONNECTIVE.sub("", s.text).split()) <= long or (lists and items_of(s.text))) and s.text[-1] != "?" and value(s) >= 0), key=lambda x: x[:2], reverse=True)
        out = []
        for w, _, s in pool:
            if len(out) >= n or w < floor:
                break
            if s in self.told or self._again(s):
                continue
            block = [s]
            # "This makes it ...": only together with the sentence it leans on
            if not s.opens and not (loose and ALONE.match(s.text)):
                before = self.all[s.at - 1] if s.at else None
                if run < 2 or before is None or before.good is None or not before.opens or before.row["id"] != s.row["id"] or before in self.told or len(out) + 2 > n:
                    continue
                block = [before, s]
            self.told += block
            while len(block) < run and len(out) + len(block) < n:
                after = self.next(block[-1])
                if after is None or after.text[-1] == "?" or after in self.told or self._again(after) or len(after.text.split()) > long or after.good < -.8 or re.match(r"In this (?:\w+ ){0,2}(?:paper|work|"
                        r"study|article|survey|report|section|chapter)\b", after.text) or not (not after.opens or after.cover >= .5 or self._tied(block[-1], after)):
                    break
                block.append(after)
                self.told.append(after)
            out += block
        return sorted(out, key=lambda s: (not s.home, s.at)) if order else out

    @staticmethod
    def _tied(a, b):
        """Two neighbours that talk about the same things: they share words that matter."""
        return len({w for w in a.line.split() if len(w) > 3 and w not in SMALL} & {w for w in b.line.split() if len(w) > 3 and w not in SMALL}) >= 2

    def sign(self, name, weight=.5, must=True):
        p = SIGN[name]
        return lambda s: weight * min(6 if name == "ways" else 3, len(set(m.group(0).lower() for m in p.finditer(s.text)))) or (-1 if must else 0)


# ---------------------------------------------------------------- diagrams and tables

OVERVIEW = re.compile(r"\b(?:architecture|overview|framework|pipeline|workflow|illustrat\w+|schematic|design|structure|components?|process|procedure|threat model|how .{0,30} works?|"
        r"diagram|system|method)\b", re.I)


def figures_of(lib, docs=None):
    marks = f" and i.doc in ({','.join('?' * len(docs))})" if docs else ""
    out = lib.rows(f"select i.*, d.title, d.domain, d.file from items i join docs d on d.id=i.doc where i.kind='figure'{marks} order by i.doc, i.page, i.id", *(docs or []))
    for r in out:
        r["meta"], r["score"], r["embedder"] = json.loads(r["meta"]), 0.0, None
    return out


def name_of(r):
    return f"{r['meta']['kind']} {r['meta']['number']}".strip()


CHART = re.compile(r"\b(?:loss|accurac(?:y|ies)|rates?|scores?|performance|results?|curves?|histograms?|comparison|ablation|plots?|trends?|versus|vs\.?|percentages?|over time|"
        r"during training|number of|" r"distributions?|distances?|probabilit(?:y|ies)|effect of|impact of|improves?|increases?|reduces?|outperforms?)\b", re.I)
SHOWS = re.compile(r"\b(?:illustrat\w+|demonstrat\w+|examples?|overview|diagram|schematic|depict\w+|visuali[sz]\w+|architecture|how .{0,40} works?|structure|taxonomy|workflow|pipeline)\b",
        re.I)


def best_figure(q, rows, overview=False, page=None, main=None):
    """The picture that shows the subject, or for a whole paper the one that shows how it all fits together."""
    best = (0, None)
    for r in rows:
        m = r["meta"]
        if not m["caption"] or not r["image"] or (not overview and re.search(r"\b(?:this|our) paper\b|\bIn Section \d", m["caption"])):       # an outline of the paper shows no thing
            continue
        caption, said, shown = (q.cover(line_of(x)) if q.words and x else 0 for x in (m["caption"], " ".join(x["text"] for x in m["mentions"]), m["labels"][:900]))
        opens = q.cover(line_of(" ".join(m["caption"].split()[:9]))) if q.words else 0
        title = q.cover(line_of(m["caption"] if re.match(r"\W*\(?(?:left|top|a)[):]", m["caption"], re.I)
                else re.split(r"(?<=[a-z)\d][.!?])\s+(?=[A-Z(])", m["caption"])[0])) if q.words else 0
        fits = bool(OVERVIEW.search(m["caption"]))
        first = re.sub(q.pattern, " ", re.split(r"(?<=[a-z)\d][.!?])\s+(?=[A-Z(])", m["caption"])[0], flags=re.I) if q.pattern else ""
        if q.words and not overview:
            everything = line_of(f"{m['caption']} {' '.join(x['text'] for x in m['mentions'])} {m['labels'][:900]}")
            if not (line_of(q.phrase) in everything or caption > .97):
                continue
            if main and len(q.words) == 1 and q.pattern and re.search(q.pattern, m["caption"], re.I) and not re.search(rf"(?<![\w-]){q.pattern}(?![\w-])", m["caption"], re.I):
                continue            # "anti-scheming training" shows no scheming
        worth = 1.4 * caption + .7 * opens + .6 * said + .8 * shown + .4 * bool(m["mentions"]) + .6 * fits + (.4 if m["kind"] == "Figure" else -.6) - .015 * r["page"] + (.8 if page
                and abs(page - r["page"]) < 2 and main in (None, r["doc"]) else 0) + .5 * (main == r["doc"]) + (.8 * bool(SHOWS.search(first)) - 1.8 * bool(CHART.search(first))
                if q.kind in ("what", "general", "how", "why") and not overview else 0)
        words = re.findall(r"[^\W\d_]{4,}", m["labels"][:900])
        drawn = shown > .95 and m["kind"] == "Figure" and main in (None, r["doc"]) and sum(w[0].isupper() for w in words) >= .5 * len(words)
        if title >= .75 or (drawn if not (q.docs and len(q.docs) == 1) else shown > .95 and m["kind"] == "Figure") or (overview and m["kind"] == "Figure"
                and (fits or (not q.words and m["mentions"]))):
            best = max(best, (worth, r), key=lambda x: x[0])
    return best[1]


@lru_cache(256)
def labels_on(image):
    """The names printed in a drawing, box by box: lines that sit on top of each other in one box belong together."""
    try:
        lines = sorted(ocr_lines(Path(image).read_bytes()), key=lambda l: (l[1], l[0]))
    except OSError:
        return ()
    boxes = []
    for x0, y0, x1, y1, t in lines:
        h = y1 - y0
        for b in boxes:
            if abs((b[2] - b[0]) / 2 + b[0] - (x0 + x1) / 2) < max(h, .3 * min(b[2] - b[0], x1 - x0)) and 0 <= y0 - b[3] + h * .35 < h * .75 and .7 < h / b[5] < 1.45:
                b[0], b[1], b[2], b[3], b[4] = min(b[0], x0), min(b[1], y0), max(b[2], x1), max(b[3], y1), f"{b[4]} {t}"
                break
        else:
            boxes.append([x0, y0, x1, y1, t, h])
    return tuple((round(b[0]), round(b[1]), round(b[2]), round(b[3]), re.sub(r"\s+", " ", b[4]).strip()) for b in boxes)


def parts_of(image):
    """-> (names of the parts without repeats, is it a drawing with named parts rather than a chart)"""
    boxes = labels_on(image)
    names = [b[4] for b in boxes]
    numeric = sum(bool(re.fullmatch(r"[\W\d.,%×xkKM-]+|\d.*", n)) for n in names)
    out = {}
    for n in names:
        n = n.strip(" .:;|-")
        if re.search(r"[A-Za-z]{3}", n) and len(n.split()) <= 5 and not re.search(r"[=<>{}\\]|\d{3}", n):
            out.setdefault(n.lower(), n)
    sample = sum(bool(re.fullmatch(r"[a-z]+", n)) for n in out.values()) > .5 * len(out)        # the words of an example sentence are no parts
    return list(out.values()), len(names) > 3 and numeric < .35 * len(names) and len(out) >= 3 and not sample


NUMBER = re.compile(r"^[~≈<>±+−-]*\s*(\d+(?:[.,]\d+)*)\s*(%|×|x|M|B|K|k|s|ms|h)?\s*(?:[±(].*)?$")


def cells_of(markdown):
    """-> (column names, [(row name, [cell or None])]). A cell is None where the lines of the PDF cannot be matched to the rows with certainty."""
    lines = [[c.strip() for c in l.strip().strip("|").split("|")] for l in markdown.split("\n\n")[0].split("\n") if l.strip().startswith("|")]
    if len(lines) < 3:
        return [], []
    clean = lambda c: re.sub(r"\s+", " ", re.sub(r"\*\*|_|\[[\d,\s]+\]", "", mend(c))).strip()
    heads, names = lines[0], []
    for i, h in enumerate(heads):       # "BLEU<br>EN-DE EN-FR" over two columns
        parts, wide = h.split("<br>"), 1
        while i + wide < len(heads) and re.fullmatch(r"Col\d+|", heads[i + wide]):
            wide += 1
        last = parts[-1].split()
        if len(names) > i:
            continue
        if wide > 1 and len(parts) > 1 and len(last) == wide:
            names += [clean(f"{' '.join(parts[:-1])} {x}") for x in last]
        else:
            names += [clean(" ".join(parts))] + [""] * (wide - 1)
    rows = []
    for l in lines[2:]:
        cells = [[clean(x) for x in c.split("<br>")] for c in l]
        n = len(cells[0])
        for k in range(n):
            rows.append((cells[0][k], [c[k] if len(c) == n else None for c in cells[1:]]))
    return [re.sub(r"^Col\d+$", "", h) for h in names], rows


def extremes(markdown, most=4):
    """[(column, highest value, its row, lowest value, its row)]"""
    names, rows = cells_of(markdown)
    rows = [(r, v) for r, v in rows if not re.match(r"\W*(?:total|sum|average|avg|mean|overall|all)\b", r, re.I)]
    out = []
    for c, name in enumerate(names[1:]):
        found = [(float(m[1].replace(",", "")), v[c], r) for r, v in rows if c < len(v) and v[c] and re.search(r"[A-Za-z]{2}", r) for m in [NUMBER.match(v[c])] if m]
        numbers = [c for _, c, _ in found]
        sure = all(c < len(v) and v[c] is not None for _, v in rows)          # a cell that may belong to another row could hold the highest value
        if sure and re.search(r"[A-Za-z]{2}", name) and len(found) >= 3 and len(found) >= .6 * len(rows) and len({r for _, _, r in found}) == len(found) and len(set(numbers)) > 2:
            top, low = max(found, key=lambda x: x[0]), min(found, key=lambda x: x[0])
            if sum(x[0] == top[0] for x in found) == 1 and sum(x[0] == low[0] for x in found) == 1:
                out.append((name.strip(" .:"), top[1], top[2], low[1], low[2]))
    return out[:most]


# ---------------------------------------------------------------- telling it

def _whole(parts):
    """'... as detailed in Sec.' + '3. The next ...': put back together what was cut at an abbreviation."""
    out = []
    for p in parts:
        if out and re.search(r"\b(?:Sec|Fig|Figs|Eq|App|Tab|No|vs|cf|approx|resp)\.$", out[-1]):
            out[-1] += " " + p
        else:
            out.append(p)
    return out


class Telling:
    """Collects the answer paragraph by paragraph and keeps the book of sources."""

    def __init__(self, shelf, many=False, simple=False):
        self.simple = simple
        self.shelf, self.many = shelf, many      # many: several papers were asked, so "the authors" has to say whose
        self.sources, self.quotes, self.blocks, self.figures, self.named = [], {}, [], [], set()

    def cite(self, row, raw=None):
        n = next((i for i, r in enumerate(self.sources, 1) if r["id"] == row["id"]), None)
        if n is None:
            self.sources.append(row)
            n = len(self.sources)
        if raw:
            self.quotes.setdefault(n, []).append(raw)
        return n

    def line(self, s, follows=False):
        """One sentence in plain words with its source at the end."""
        t, title = s.text, short_name(s.row["title"] or "")
        if follows is False and LINK.match(t):          # None: it follows, but nobody has been named yet
            t = LINK.sub("", t)
            t = t[:1].upper() + t[1:]
        if follows is False:
            t = re.sub(r"^(We|The \w+(?: \w+)?) also (?=\w)", r"\1 ", t)
        t = plain(t, self.shelf.seen)
        for pattern, easy in SIMPLER if self.simple else ():
            t = pattern.sub(lambda m: easy.capitalize() if m[0][0].isupper() else easy, t)
        if follows:          # "The authors use X. They also ..."
            t = re.sub(r"\b([Tt])he authors’ ", lambda m: "Their " if m[1] == "T" else "their ",
                    re.sub(r"\b([Tt])he authors (?=\w)", lambda m: "They " if m[1] == "T" else "they ", t, count=1), count=1)
        elif self.many and s.row["doc"] not in self.named:
            new = re.sub(r"\b([Tt]he) authors(?![’\w])(?! of)", rf"\1 authors of “{title}”", t,
                    count=1) if not t.startswith("The authors’ ") else re.sub(rf"^The authors’ ((?:\w+ ){{0,3}}?{NOUNS}(?: {NOUNS})?)\b", rf"The \1 in “{title}”", t)
            named = re.sub(r"^(In )?[Tt]his (paper|work|study|article|survey|report)\b", lambda m: f"{m[1] or ''}{'the' if m[1] else 'The'} {'paper' if m[2] == 'work' else m[2]} “{title}”",
                    t)
            new = named if named != t else new
            if new != t:
                self.named.add(s.row["doc"])
            t = new
        n = self.cite(s.row, s.raw)
        quoted = re.search(r"\.([\"”’)]+)$", t)
        return f"{t[:quoted.start()]}{quoted[1]} [{n}]." if quoted else f"{t[:-1]} [{n}]{t[-1]}" if t[-1] in ".!?" else f"{t} [{n}]."

    def runs(self, sentences):
        """Groups of sentences that follow each other in the paper."""
        out = []
        for s in sentences:
            if out and s.row["doc"] == out[-1][-1].row["doc"] and 0 < s.at - out[-1][-1].at <= 2 and s.head == out[-1][-1].head:
                out[-1].append(s)
            else:
                out.append([s])
        return out

    def join(self, run):
        out, named = [], False
        for i, s in enumerate(run):
            out.append(self.line(s, True if named else None if i else False))
            named = "the authors" in out[-1].lower() or (named and "they" in out[-1].lower())
        return " ".join(out)

    def say(self, sentences, title=None, bullets=None):
        """A paragraph when the sentences belong together, a list when they are separate points."""
        if not sentences:
            return False
        if title:
            self.blocks.append(f"### {title}")
        items = items_of(sentences[-1].text) if len(sentences) < 3 else None
        if items:           # the last sentence is a list: shown as one
            n, (before, points) = self.cite(sentences[-1].row, sentences[-1].raw), items
            self.blocks.append(" ".join([self.line(s) for s in sentences[:-1]] + [f"{plain(before, self.shelf.seen)} [{n}]:"]))
            self.blocks.append("\n".join(f"- {plain(x, self.shelf.seen)} [{n}]." for x in points))
            return True
        runs = self.runs(sentences)
        if bullets or (bullets is None and len(runs) > 1):
            self.blocks.append("\n".join(f"- {self.join(r)}" for r in runs))
        else:
            self.blocks += [self.join(r) for r in runs]
        return True

    def papers(self, sentences, title):
        """One entry per paper, led by its name."""
        if not sentences:
            return False
        self.blocks.append(f"### {title}")
        many, self.many, by = self.many, False, {}
        for s in sentences:
            by.setdefault(s.row["doc"], []).append(s)
        self.blocks.append("\n".join(f"- **{short_name(group[0].row['title'])}:** " + " ".join(self.join(r) for r in self.runs(sorted(group, key=lambda s: s.at))) for group in by.values()))
        self.many = many
        return True

    def picture(self, row):
        self.figures.append(row)
        self.blocks.append(f"![{name_of(row) or 'Picture'}, page {row['page']}](figure:{row['id']})")

    def caption(self, row):
        """The title of a picture, then whatever else its caption explains."""
        clean = lambda x: re.sub(r"\s+", " ", re.sub(r"\s*\([^()]*et al\b[^()]*(?:\([^()]*\)[^()]*)*\)", "", x)).strip()
        clean = lambda x, more=clean: re.sub(r"\s+", " ", CITE_NUM.sub("", CITE_GROUP.sub("", mend(more(x))))).strip()
        n, parts = self.cite(row), [clean(p).replace("\u00a0", " ") for p in re.split(r"(?<=[.!?])[ \t\n]+(?=\S)", ABBREV.sub(lambda m: m[0].rstrip() + "\u00a0", row["meta"]["caption"]))]
        name, told = name_of(row) or "This picture", " ".join(self.quotes.get(n, []))
        sides = re.match(r"\((left|top)\)\s*(.+?)[.;,]?\s*\((right|bottom)\)\s*(.+)", " ".join(parts[:3]), re.I)
        if sides:
            where = dict(left="On the left", right="On the right", top="At the top", bottom="At the bottom")
            half = lambda x: re.sub(r"(?<=[a-z)])\. (?=[A-Z])", f" [{n}]. ", plain(x, self.shelf.seen).rstrip(".")) + f" [{n}]."
            return f"{name} has two halves [{n}]. {where[sides[1].lower()]}: {half(sides[2])} {where[sides[3].lower()]}: {half(sides[4])}"
        away = lambda x: re.sub(r",? as (?:detailed|described|explained|shown|defined|discussed|given) in (?:Sec(?:tion|\.)?|App(?:endix|\.)?|Fig(?:ure|\.)?|Table)\s*[\w.]*\d|"
                r"\s*\((?:see |cf\.? )?(?:Sec(?:tion|\.)?|App(?:endix|\.)?)\s*[\w.]+\)", "", x)
        parts = [away(p) for p in _whole(parts)]
        first, rest = parts[0].rstrip("."), parts[1:6]
        if told and first[:60] in mend(told):          # the caption has already been part of the explanation
            return f"{name} shows this in a picture [{n}]."
        out = f"{name} shows this, in the authors’ words: “{first}” [{n}]." if len(first.split()) > 14 and VERB.search(first) else f"{name} is titled “{first}” [{n}]."
        for p in rest:
            if re.match(r"(?:See |Refer to |More |Further |Additional )?(?:Tables?|Figures?|Fig\.|Sections?|Appendix|Appendices|details?|examples?|results?)\b.{0,60}\b(?:shows?|contains?|"
                    r"provides?|gives?|lists?|presents?|are|is|in|can be found) (?:in |the )?(?:more|additional|further|other|full|complete|details|Appendix|Section|Table|shown|given|"
                    r"provided)", p):
                continue        # it only points elsewhere
            if quality(re.sub(r"\.\.\.|…", " ", re.sub(r"^\([\w ]{1,12}\) ", "", p))) is not None and len(out.split()) < 110:
                out += f" {plain(p, self.shelf.seen).rstrip('.')} [{n}]."
        return out

    def text(self):
        return "\n\n".join(self.blocks)

    def long(self, words=250):
        return len(self.text().split()) > words


def _definitions(lib, q, most=60):
    """The passages that say what the thing is, wherever they stand: a glossary is rarely among the passages that use a word most often."""
    names, ids = [q.phrase] + ([q.short] if q.short else []) + [q.shelf.long[w] for w in q.words if len(q.words) == 1 and w in q.shelf.long], set()
    for name in names:
        words = re.findall(r"[^\W_]+", name)
        words[-1] = re.sub(r"(?<=\w\w[^s])s$", "", words[-1])
        ids |= {r["rowid"] for r in lib.rows("select rowid from words where words match ?", f'"{" ".join(words)}" *')}
    said = "|".join(r"[\s-]+".join(map(re.escape, re.sub(r"(?<=\w\w[^s])s$", "", n).split())) for n in names)
    says = re.compile(rf"(?P<first>(?:^|[.!?:•]\s+|\d\s+)(?:[A-Z][\w-]+ )?(?:An? |The )?)?[“‘\"']?\b(?:{said})\w{{0,3}}[”’\"']?\s*(?:\([^)]*\)\s*)?(?:[:—–]|,? (?:is|are|refers?|means?|"
            rf"aims?|involves?|denotes?|" rf"describes?|occurs?|consists?|provides?)\b)|\b(?:called|known as|defined?|termed|referred to as)\b.{{0,30}}(?:{said})", re.I)
    found = []
    for r in passages(lib, q.docs, sorted(ids)[:3000]) if ids else []:
        hits = list(says.finditer(r["text"]))
        if hits:
            found.append((2 * (zone(r["section"]) == "glossary") + any(m["first"] is not None for m in hits), -r["id"], r))
    return [r for *_, r in sorted(found, key=lambda x: x[:2], reverse=True)[:most]]


def gather(lib, q, many=40):
    """The passages worth reading for this question and how well each of them matches."""
    rank, rows = {}, {}
    small = q.docs and lib.rows(f"select count(*) n from items where kind='text' and doc in ({','.join('?' * len(q.docs))})", *q.docs)[0]["n"] <= 900
    asked = [q.full] + ([" ".join(q.words + [w for f in q.terms for x in f[1] for w in x.split() if len(q.words) < 4])] if q.words else [])
    for text in asked if q.words else asked[:1]:
        for i, r in enumerate(lib.search(text, q.docs, many)):
            if r["kind"] != "figure":
                rank[r["id"]], rows[r["id"]] = max(rank.get(r["id"], 0), 1 / (1 + i / 6)), r
    if small:
        rows |= {r["id"]: r for r in passages(lib, q.docs)}
    elif q.words:               # the exact name, wherever it stands
        ids = [r["rowid"] for r in lib.rows("select rowid from words where words match ? order by bm25(words) limit 60", '"' + " ".join(re.findall(r"[^\W_]+", q.phrase)) + '"')]
        rows |= {r["id"]: r for r in passages(lib, q.docs, ids) if r["id"] not in rows}
        if q.kind in ("what", "general") and q.pattern:
            rows |= {r["id"]: r for r in _definitions(lib, q) if r["id"] not in rows}
    return [rows[i] for i in sorted(rows)], rank


def passages(lib, docs=None, ids=None):
    where, args = ["i.kind='text'"], []
    for column, values in (("i.doc", docs), ("i.id", ids)):
        if values is not None:
            where.append(f"{column} in ({','.join('?' * len(values))})")
            args += values
    out = lib.rows(f"select i.id,i.doc,i.kind,i.page,i.page_end,i.section,i.text,i.image,i.meta,d.title,d.domain,d.file from items i join docs d on d.id=i.doc where {' and '.join(where)} "
            f"order by i.id", *args)
    for r in out:
        r["meta"], r["score"] = {}, 0.0
        if r["page"] == 1 and re.search(r"[∗†‡*]|[a-z]\d(?:,|$)|^[A-Z][a-z]+ (?:[A-Z][\w.-]* )*[A-Z][a-z]+(?:, | and )[A-Z][a-z]+ [A-Z]", r["section"] or "") and not zone(r["section"]):
            r["section"] = "Abstract"
    return out


EASIER = "Explain it more simply"
SIMPLEST = ("That was the simplest version I can give. I explain with sentences from your papers and cannot make up easier ones. "
            "It often helps to ask about the difficult words one at a time.")


def answer(lib, question, docs=None, before=None):
    """The whole way from a question to an explanation. -> {answer, sources, figures, quotes, next, note, kind, focus}"""
    shelf = Shelf.of(lib)
    side = at_side(lib, shelf, question, docs, before)
    if side:
        question, docs, picture, lead, note = side
    q = Question(question, shelf, docs, None if side else before)
    t = Telling(shelf, many=not q.docs or len(q.docs) > 1, simple=q.simple)
    if side:
        q.note, q.picture = note or ("Following on from the picture." if (before or {}).get("figure") == picture["id"] else None), picture
        if picture and (before or {}).get("figure") != picture["id"]:
            t.picture(picture)
        if lead:
            t.blocks.append(f"{lead[0]} [{t.cite(lead[1], lead[2])}].")
    if not q.words and not q.docs and q.kind in ("what", "general", "ways", "list", "count", "example", "compare"):
        t.blocks.append("What would you like me to explain? Name a term, a method or one of your papers, and I will look it up.")
        return _result(q, t, starters(lib, 3), refused=True)
    repeated = q.again == "simply" and q.last.get("simple")
    if repeated and (q.last.get("helped") or q.kind not in ("what", "how", "why", "general")):
        t.blocks.append(SIMPLEST)
        return _result(q, t, [x for x in q.last.get("next", []) if x != EASIER], refused=True)
    if q.kind == "figures":
        _tell_figures(lib, q, t)
        return _result(q, t, [])
    if q.again == "simply" and q.kind in ("figure", "section"):
        q.note = "The same in easier words."
    if q.kind == "figure" and _tell_figure(lib, q, t):
        return _result(q, t, _next(lib, q, t))
    if q.kind == "summary" and not q.words and q.docs and len(q.docs) > 1:
        _tell_shelf(lib, q, t)
        return _result(q, t, [f"Summarise “{short_name(shelf.docs[d]['title'])}”" for d in q.docs[:3]])
    if q.kind in ("about", "section", "equation") and q.docs and dict(about=_tell_about, section=_tell_section, equation=_tell_equation)[q.kind](lib, q, t):
        return _result(q, t, _next(lib, q, t))
    rows, rank = gather(lib, q)
    notes = [r for r in rows if r["kind"] == "note" and q.words and q.cover(line_of(r["text"])) >= .6]
    seen_docs = list(dict.fromkeys(r["doc"] for r in rows if r["kind"] == "text"))[:40]
    pictures = [r for r in figures_of(lib, seen_docs) if q.pattern and re.search(q.pattern, r["meta"]["caption"] or "", re.I)][:40] if q.kind in ("what", "general") and seen_docs else []
    sentences = read([r for r in rows if r["kind"] == "text"], pictures, shelf.seen)
    meaning = lib.brain.closeness if lib.brain.can_embed() else None
    ev = Evidence(q, sentences, rank, meaning)
    missing = _missing(q, ev, notes)
    if missing:
        t.blocks.append(missing)
        t.sources = [r for r in rows if rank.get(r["id"], 0) >= .5][:3]
        return _result(q, t, [], refused=True)
    if repeated:
        found = _examples(q, ev)
        q.note, q.helped = "Perhaps an example from the papers helps." if found else None, True
        if not t.say(found):
            t.blocks.append(SIMPLEST)
        return _result(q, t, [x for x in q.last.get("next", []) if x != EASIER], refused=not found)
    tell = dict(summary=_tell_summary, review=_tell_review, limits=_tell_limits, example=_tell_example, results=_tell_results, data=_tell_data, compare=_tell_compare).get(q.kind,
            _tell_thing)
    tell = _tell_more if q.skip else tell
    if not tell(lib, q, t, ev) and not (tell is not _tell_thing and _tell_thing(lib, q, t, ev)) and not t.blocks:
        # nothing fits the way it was asked, so what the papers say about it at all
        asked, q.kind, one = q.kind, "general", q.docs and len(q.docs) == 1
        found = _tell_thing(lib, q, t, ev)
        if not found and not notes:
            t.blocks.append(f"The source does not answer this. {'The paper mentions' if one else 'Your papers mention'} “{q.phrase}”, but in no sentence I could quote. The closest "
                    f"passages are " f"listed as sources.")
            t.sources = [r for r in rows if rank.get(r["id"], 0) >= .5][:3]
            return _result(q, t, [], refused=True)
        if found and asked == "why":
            q.note = f"{'The paper gives' if one else 'Your papers give'} no reason in so many words. This is what {'it says' if one else 'they say'} about {q.phrase}."
    if q.kind in ("what", "how", "why", "general", "summary") and not q.skip and not t.long(420):
        _words_to_know(q, t, ev, 4 if q.simple else 2)
    if q.simple and not q.skip and q.kind in ("what", "how", "why", "general", "summary"):
        q.note = "The short version, with the difficult words explained." if "### Words to know" in t.blocks else "The short version."
    if notes:
        t.blocks.append("### From your own notes")
        t.blocks.append("\n".join(f"- {r['text'][:500].rstrip('.')} [{t.cite(r)}]." for r in notes[:3]))
    return _result(q, t, _next(lib, q, t, ev))


def _spell_out(t, most=3):
    """'ASR' -> 'ASR (attack success rate)' where it first comes up, when the papers say what it stands for."""
    told, done = t.text().lower(), [0]

    def full(m):
        long = t.shelf.long.get(m[1].lower())
        if done[0] >= most or not long or m[1] == "AI" or t.shelf.seen(m[1]) < 8 or re.sub(r"s$", "", long) in told or m[1] in used:
            return m[0]
        used.add(m[1])
        done[0] += 1
        return f"{m[0]} ({long if m[2] or long.endswith('ss') else re.sub(r's$', '', long)})"
    used = set()
    for i, block in enumerate(t.blocks):
        if not block.startswith(("#", "!")):
            t.blocks[i] = re.sub(r"(?<![\w“(-])([A-Z]{2,5})(s?)(?![\w-]| ?\()", full, block)


def _result(q, t, more, refused=False):
    if not refused:
        _spell_out(t)
    return dict(answer=t.text(), sources=t.sources, figures=t.figures, quotes=t.quotes, next=more, note=q.note, kind=q.kind, refused=refused,
            focus=dict(kind=q.kind, words=q.words, text=q.text, on=q.on, simple=q.simple, helped=getattr(q, "helped", False), next=more,
            figure=(t.figures[0] if t.figures else q.picture or {}).get("id"), many=not (q.docs and len(q.docs) == 1),
            told=sorted(q.skip | {raw for raws in t.quotes.values() for raw in raws}), docs=q.docs if q.docs and len(q.docs) == 1
            else list(dict.fromkeys(r["doc"] for r in t.sources if r["doc"]))[:1]))


def _missing(q, ev, notes):
    """The reason for not answering, or None when the papers do cover the question."""
    if not q.words or notes:
        return None if ev.all else "There is no readable text in this paper, so I cannot explain it."
    where = f"“{short_name(q.shelf.docs[q.docs[0]]['title'])}”" if q.docs and len(q.docs) == 1 else f"your {len(q.docs) if q.docs else len(q.shelf.docs)} papers"
    lines = [ev.all[i].line + (ev.all[i + 1].line if i + 1 < len(ev.all) and ev.all[i + 1].row["id"] == ev.all[i].row["id"] else "") for i in range(len(ev.all))]
    unknown = [w for w, term in zip(q.words, q.terms) if not any(f in l for l in lines for f in term[1] | term[2])]
    best = max((q.cover(l) for l in lines), default=0)
    asked = not q.named and len(q.words) == 2 and re.match(r"\W*(?:what(?: is|’s|'s| are)|define|explain|tell me about)\b", q.text, re.I)
    apart = asked and not unknown and best < .97 and not any(line_of(q.phrase) in l for l in lines)       # a two-word name whose words never stand together
    # "the best movie of 2020": one rare word on its own does not make a passage fit a question of three
    alone = len(q.words) > 2 and not (q.docs or q.named or q.sides) and max((sum(any(f in l for f in term[1]) for term in q.terms) for l in lines), default=0) < 2
    if not apart and not alone and best >= (.62 if len(q.words) > 1 else .7) and max((s.cover for s in ev.all if s.good is not None), default=0) >= .5:
        if len(q.words) > 2 or q.named or q.sides or q.kind not in ("what", "how", "why", "general", "ways", "example", "count"):
            return None
        hits = [s for s in ev.all if s.good is not None and q.cover(s.line) >= .95]
        if any(q.cover(line_of(f"{s.head} {s.row['section']} {s.row['title']}")) >= .9 for s in hits) or max((ev.defines(s) for s in hits), default=0) >= .4:
            return None
        if q.docs and len(q.docs) == 1:
            q.note = q.note or (f"The paper mentions {q.phrase} only briefly." if 0 < len(hits) < 4 else None)
            return None
        docs = [s.row["doc"] for s in hits]
        if len(hits) > 4 and max(map(docs.count, docs)) > 4 and q.kind != "how" and q.shelf.topic(q.words[-1]):        # no definition, but one paper has much to say about it
            return None
        return f"The source does not answer this. Your papers mention “{q.phrase}” only in passing and do not explain it. The places are listed as sources." if hits else f"The source does not answer this. The words of your question come up in {where}, but never together, so anything I said would be a guess. The closest passages are listed as sources."
    if unknown:
        names = " and ".join(f"“{w}”" for w in unknown[:3])
        return f"The source does not answer this. I looked through {where}, and {names} {'does' if len(unknown) == 1 else 'do'} not come up. Add a paper about it, or ask in other words."
    return f"The source does not answer this. The words of your question come up in {where}, but never together, so anything I said would be a guess. The closest passages are listed as sources."


def _subject(q, words=None):
    """The subject as a heading: 'FGSM (fast gradient sign method)', 'Self-attention'."""
    words = words or q.words
    out = " ".join(w.upper() if w in q.shelf.long and len(w) < 6 else w for w in words)
    if len(words) == 1 and words[0] in q.shelf.long:
        out += f" ({q.shelf.long[words[0]]})"
    return out[:1].upper() + out[1:]


def _tell_more(lib, q, t, ev):
    """What the papers say beyond the last answer."""
    about = dict(limits="limit", results="result", data="data", example="example").get(q.kind)          # more limits, not just more
    value = ev.sign(about, .6) if about else lambda s: ev.sign("how", .2, False)(s) + ev.sign("why", .2, False)(s) + .5 * ev.defines(s)
    found = ev.pick(value, n=7, need=.55, floor=2.2, run=3)
    t.say(found)
    _add_figure(lib, q, t, ev, q.docs or list({s.row["doc"] for s in found}))
    if not t.blocks:
        t.blocks.append(f"I have already told you what {'the paper says' if q.docs and len(q.docs) == 1 else 'your papers say'} about {q.phrase or 'this'}. Ask about one part of it, and "
                f"I will look there.")
        return True
    return True


def _read_entry(q, s):
    """An entry of a glossary as a sentence: "Benchmark: A standardised test ..." -> "A benchmark is a standardised test ..."."""
    if zone(s.row["section"]) != "glossary":
        return
    m = re.match(r"[“‘\"']?([^:]{2,60}?)[”’\"']?:\s+(\S.+)$", s.text)
    name, rest = (m[1], m[2]) if m else (s.head.split(": ")[-1], s.text) if s.home and s.since == 0 else (None, None)
    if not name:
        return
    if re.match(rf"(?:(?:An?|The)\s+)?{re.escape(name)}\b", rest, re.I):           # "Outer alignment: The outer alignment problem is ..."
        s.text = rest
        return
    first, lower = rest.split()[0], name if re.search(r"[A-Z]", re.split(r"[ (]", name)[0][1:]) else name[:1].lower() + name[1:]
    counted = re.search(r"\ban?\s+[\w-]+", q.text, re.I) or re.search(r"(?<!s)s\W*$", q.phrase)
    if counted and not re.search(r"(?:ing|ity|ness|tion|ism)$", re.sub(r"\s*\(.*", "", lower)):
        name = f"{'An' if lower[0] in 'aeiou' else 'A'} {lower}"
    s.text = f"{name} {'is' if first in ('A', 'An', 'The', 'Any') else 'means'} {rest if re.search(r'[A-Z]', first[1:]) else rest[:1].lower() + rest[1:]}"


def _tell_thing(lib, q, t, ev):
    """What something is, how it works, or why it is so."""
    unit = re.compile(r"\d[\d.,]* ?(?:milli|micro)?(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?)\b" if re.search(r"\bhow (?:long|fast)\b", q.text, re.I) else r"(?!)", re.I)
    digits = lambda s: .5 * bool(re.search(r"\d", s.text)) + .3 * bool(re.search(r"\b(?:N|h|k) ?= ?\d", s.text)) + 2.2 * bool(unit.search(s.text))
    listing = re.compile(r"\b(?:types?|categor\w+|kinds?|classes|include|includes|including|such as|namely|first|second|third|two|three|four|five|several)\b", re.I)
    cause = re.compile(rf"\bcauses? of\b|\b(?:causes?|caused|leads? to|led to|results? in|gives? rise to|responsible for|reasons? (?:for|why|that)|explains? (?:why|"
            rf"the existence of))\b.{{0,50}}{q.pattern}|"
            rf"{q.pattern}.{{0,60}}\b(?:due to|because|caused by|aris\w+ (?:from|because|when)|results? from|stems? from|(?:result|consequence) of|explained (?:by|as))\b" if q.pattern
            else r"(?!)", re.I)
    how, why = ev.sign("how", .22, False), lambda s: ev.sign("why",
            .7)(s) + 1.1 * bool(cause.search(s.text)) + .6 * bool(re.match(r"(?:Since|Because|The (?:main |key )?(?:reason|motivation|purpose|goal|idea))\b",
            s.text)) + 1.0 * bool(COUNTED.search(s.text) and ev.points(s))
    if t.many:          # what the authors of one paper did says little about the thing itself
        aside = lambda s: .7 * bool(SIGN["did"].search(s.text)) + .3 * bool(re.search(r"\b(?:benchmark|dataset|table|figure|appendix)\b", s.text, re.I))
    else:
        aside = lambda s: .4 * bool(SIGN["did"].search(s.text)) if main_topic is False else 0
    main_topic = bool(ev.own_topic)
    purpose = re.search(r"\b(?:used? for|purpose|role|job|(?:good|needed|there) for)\b|\bwhat (?:does|do) .+ do\b|\bwhat (?:is|are) .+ for\b", q.text, re.I)
    first = dict(what=(lambda s: 1.2 * ev.defines(s) + .3 * bool(DOES.search(s.text)) + .9 * bool(q.pattern
            and re.search(rf"{q.pattern}(?: [\w-]+){{0,2}} (?:is |are |can be )?(?:used |needed |applied )?{DOES.pattern}", s.text, re.I))) if purpose else lambda s: 2.4 * ev.defines(s),
            general=lambda s: 2.0 * ev.defines(s), how=lambda s: 1.0 * ev.defines(s) + 1.6 * how(s), why=why, count=digits, ways=lambda s: ev.sign("ways", .5)(s)
            + .4 * bool(re.search(r"\beither\b.+\bor\b|\bfirst\b.+\bsecond\b|\(1\).+\(2\)",
            s.text)) - .7 * bool(re.search(r"\black\w*\b|\binsufficient\b|\bfails?\b|\bcannot\b|\bunsatisf\w+|\bdifficult\b|\bharder\b|\bevad\w+|\bbypass\w*|\bdespite\b",
            s.text)) - aside(s) - 1.2 * bool(re.search(r"\b(?:new|introduc\w+|propos\w+) (?:[\w-]+ ){0,3}(?:attack|jailbreak)|\battackers? (?:can|could|may|might)\b", s.text, re.I))
            + .6 * bool(re.search(r"\bdefen[cs]es? (?:\w+ ){0,3}(?:include|rewrite|use|work|detect|prevent|filter|block|isolat)\w*|\bto (?:defend|protect|mitigate|prevent)\b", s.text, re.I))
            if SIGN["ways"].search(s.text) else -1, list=lambda s: .45 * min(3, len(listing.findall(s.text))) + .5 * ev.defines(s)
            + .9 * bool(re.search(r"(?:[\w’-]+(?: [\w’-]+){0,4}, ){2,}(?:and|or) \w|\(1\).+\(2\)|\bfirst\b.+\bsecond\b", s.text)) - (0 if items_of(s.text) else aside(s))
            + 1.2 * bool(items_of(s.text)) - 1.0 * bool(re.search(r"\b(?:hope|aim|intend|serve as)\b", s.text))).get(q.kind, how)
    listed = q.kind in ("list", "ways", "what", "general")
    # "Attacks with crafted prompts are common. These techniques, known as X, ...": the definition together with what it leans on
    own = {d["id"] for d in q.shelf.docs.values() if len(q.words) > 1 and line_of(q.phrase) in line_of(d["title"])}         # the papers that are called like it know best
    clear = lambda s: 2.4 * ev.defines(s) + .5 * (0 < len(own) < 4 and s.row["doc"] in own) if ev.defines(s) >= .8 else -1
    lead = (ev.pick(clear, n=1, need=.85, lists=listed, loose=True) or ev.pick(clear, n=2, need=.85, run=2) if q.kind in ("what", "general") and not purpose
            else None) or (ev.pick(first, n=1, need=.85, lists=listed, loose=True) if q.kind == "what" and len(q.words) > 1 else None) or ev.pick(first, n=2 if q.kind == "count" else 1,
            need=.6, run=2 if q.kind == "count" else 1, lists=listed, loose=True) or ev.pick(first, n=2, need=.4, run=2)
    if not lead:
        return False
    entry = zone(lead[0].row["section"]) == "glossary"
    for x in lead:
        _read_entry(q, x)
    one = q.docs and len(q.docs) == 1
    if (q.kind in ("what", "general") and not q.note and max(ev.defines(x) for x in lead) < .45 and not entry
            and re.fullmatch(rf"\W*(?:please )?(?:what(?: is|[’']?s| are)|define|explain)\s+(?:(?:an?|the)\s+)?{q.pattern}\W*", q.text, re.I)):
        q.note, last = f"I found no definition of “{q.phrase}” in {'this paper' if one else 'your papers'}, so this is what {'it says' if one else 'they say'} about it.", q.words[-1]
        if len(q.words) == 2 and q.shelf.seen(last) < 150:          # "data poisoning": then what "poisoning" is
            wider = q.about([q._term(last)], [last])
            about = Evidence(wider, read(_definitions(lib, wider), (), q.shelf.seen))
            found = about.pick(lambda s: 2.4 * about.defines(s) if about.defines(s) >= .9 else -1, n=1, need=.85, loose=True)
            if found:
                ev.told += [s for s in ev.all if s.raw == found[0].raw]
                t.say(found, bullets=False)
    points = ev.points(lead[-1])
    if points:
        ev.told += points
        t.say(lead, bullets=False)
        t.blocks.append("\n".join(f"- {t.line(p, None)}" for p in points))
    after = None if points or entry else ev.next(lead[-1])        # "This consists of ...", or the sentence that finishes the thought
    if after and q.kind != "count" and not items_of(lead[-1].text) and after not in ev.told and len(after.text.split()) < 40 and (after.goes_on
            or (after.opens and ev._tied(lead[-1], after))):
        lead.append(after)
        ev.told.append(after)
    if not points:
        t.say(lead, bullets=False)
    other = re.match(rf"(?:The )?([\w -]{{3,40}}?),? (?:(?:is|are) )?(?:(?:also|sometimes|often|commonly|otherwise) )?(?:known as|called|referred to as|"
            rf"termed) (?:\w+ ){{0,2}}[“\"']?{q.pattern}", lead[0].text, re.I) if q.pattern and q.kind in ("what", "general") else None
    names = [w for w in re.findall(r"[^\W_]+(?:-[^\W_]+)*", other[1].lower()) if w not in SMALL and w not in FILLER] if other else []
    if names and set(names) != set(q.words):        # "X is also known as Y": then what X is answers the question
        one = q.about([q._term(w) for w in names], names)
        found, order = gather(lib, one)
        about = Evidence(one, read([r for r in found if r["kind"] == "text"], (), q.shelf.seen), order)
        about.told = list(ev.told)
        t.say(about.pick(lambda s: 2.4 * about.defines(s), n=2, need=.9, floor=4.0, run=2), bullets=False)
    main, last = lead[0].row["doc"], lead[-1]
    if q.kind == "count":
        t.say(ev.pick(digits, n=2, need=.6, floor=2.2, docs=[main]), "Around it")
        return True
    if q.kind in ("list", "ways") and items_of(lead[-1].text):
        _add_figure(lib, q, t, ev, [main], last)
    elif q.kind == "list" and _tell_list(lib, q, t, ev):
        return True
    elif q.kind in ("list", "ways"):
        found = ev.pick(first, n=6, need=.6, floor=2.6, run=2, docs=None if t.many else [main], order=not t.many)
        if t.many and len({s.row["doc"] for s in found}) > 1:
            t.papers([r[0] for r in t.runs(found)], "What the papers suggest" if q.kind == "ways" else "In more detail")
        else:
            t.say(found, "In more detail")
        _add_figure(lib, q, t, ev, [main], last)
    else:
        near = last if not entry and (not t.many or ev.defines(lead[0]) >= .8) else None
        if q.kind == "why":
            t.say(ev.pick(lambda s: why(s) - aside(s), n=3, need=.55, floor=2.2, run=2), "More reasons")
        if q.simple:
            if q.kind != "why":
                t.say(ev.pick(lambda s: ev.sign("how", .28, False)(s) + .4 * ev.defines(s) - aside(s), n=2, need=.6, floor=2.4, run=2, near=near), "How it works, in short")
            t.say(ev.pick(ev.sign("example", 1.0), n=2, need=.8, floor=4.0, run=2), "An example")
            _add_figure(lib, q, t, ev, [main], last)
            return True
        if _tell_list(lib, q, t, ev):
            return True
        if not (q.kind in ("how", "what") and main in ev.own_topic and _tell_tour(q, t, ev, main, "How it works, part by part")):
            t.say(ev.pick(lambda s: ev.sign("how", .28, t.many)(s) + .4 * ev.defines(s) - aside(s) - 1.2 * bool(q.kind == "how" and TESTED.search(s.text))
                    if ev.sign("how", .28, t.many)(s) >= 0 else -1, n=3 if q.kind == "why" else 5, need=.6, floor=2.6, run=3, near=near), "How it works" if q.kind in ("how", "why")
                    else "In more detail")
        _add_figure(lib, q, t, ev, [main], last)
        if q.kind != "why" and not t.long(300):
            t.say(ev.pick(lambda s: ev.sign("why",
                    .55)(s) - aside(s) - 1.5 * bool(re.search(r"\breasons? (?:why|that|for)\b.{0,90}\b(?:cannot|can not|fail|does not|do not|unable|not)\b|"
                    r"\bcannot (?:readily )?(?:account|explain)", s.text)), n=2, need=.6, floor=2.4, run=2), "Why it matters" if q.kind != "how" else "Why it is done this way")
    if not t.long():
        t.say(ev.pick(ev.sign("example", 1.0), n=2, need=.8, floor=4.0, run=2), "An example")
    if not t.long(300):
        t.say(ev.pick(lambda s: ev.sign("care", .6)(s) - .5 * aside(s), n=2, need=.8, floor=3.2, run=2), "Keep in mind")
    if t.many and q.kind not in ("list", "ways"):
        others, seen = [], {r["doc"] for r in t.sources}
        for s in ev.pick(lambda s: first(s) - aside(s) if first(s) >= 0 and (ev.defines(s) >= .4 or q.kind not in ("what", "general")) else -1, n=14, need=.8, floor=3.4, order=False):
            if s.row["doc"] not in seen:
                seen.add(s.row["doc"])
                others.append(s)
        t.papers(others[:2 if t.long() else 3], "What other papers say")
    return True


DOES = re.compile(r"\b(?:to|for|that|which) (?:convert|turn|map|comput|combin|produc|predict|normali[sz]|prevent|allow|obtain|get|project|transform|select|decid|filter|stor|generat|"
        r"detect|ensur|reduc|improv|help|mak|giv|preserv|connect|provid|enabl|add|control|measur|represent)\w*", re.I)
TESTED = re.compile(r"\b(?:conduct|perform|run|carry out) (?:an? |\w+ ){0,3}(?:evaluations?|experiments?|stud(?:y|ies)|ablations?)\b|\bcompar\w+ .{0,60}\bbaselines?\b|"
        r"\bexplore (?:several|various|different) defen[cs]es\b|\b(?:our|the) (?:\w+ )?results show\b|\bis effective\b", re.I)
ANNOUNCES = re.compile(r"(?:In this (?:section|subsection|appendix|part)\b|(?:Here,? )?[Ww]e (?:first |then |next |now |briefly )?(?:characteri[sz]e|discuss|detail|outline|elaborate|"
        r"review|summari[sz]e|formali[sz]e|provide (?:an overview|(?:more )?details))\b)")


def _tell_list(lib, q, t, ev):
    """When a paper is called like the things that are asked for, its sections go through them one by one."""
    if not re.search(r"s\b", q.phrase) or len(q.words) < 2 or not re.search(r"\b(?:what|which|list|name|give|tell)\b", q.text, re.I):
        return False
    title = lambda d: re.sub(r"[:?].*", "", d["title"])
    named = [d for d in q.shelf.docs.values() if (not q.docs or d["id"] in q.docs) and len(stems(title(d))) < 9
            and sum(any(f in line_of(title(d)) for f in term[1]) for term in q.terms) >= max(2, .6 * len(q.terms))
            and any(line_of(w).strip() in line_of(title(d)) and w.endswith("s") for w in q.words)]
    if len(named) != 1:
        return False
    top = lambda r: re.match(r"\W*(\d+)[.)]?\s+(?!\d)(.{4,90})$", r["section"] or "")
    rows = [r for r in passages(lib, [named[0]["id"]]) if top(r) and zone(r["section"]) not in ("intro", "abstract", "related", "end", "back", "glossary")]
    names = list(dict.fromkeys(r["section"] for r in rows))
    if not 3 <= len(names) <= 12:
        return False
    sentences = read(rows, (), q.shelf.seen)
    t.blocks.append("### One by one")
    return _tell_parts(t, ev, sentences, lambda s: top(s.row)[2].strip(" ."), most=12)


def tour(q, ev, doc, most=6):
    """A walk through the method: for each of its parts, in the order of the paper, the sentence that says best what it does."""
    parts, top = {}, {}
    for s in ev.all:
        if s.row["doc"] != doc:
            continue
        section = s.row["section"] or ""
        number, z = re.match(r"^\W*((?:\d+)|[IVX]+(?=\.))((?:\.\d+)*)[.)]?\s", section), zone(section)
        if number and not number[2]:
            top[number[1]] = z
        over = top.get(number[1], "") if number else ""
        if (z in ("end", "back") or "results" in (z if number and not number[2] else "", over)) and len(parts) >= 3:
            break
        if not number or {z, over} & {"intro", "abstract", "related", "results", "end", "back", "glossary"}:
            continue
        label = re.sub(r"^\W*(?:\d+(?:\.\d+)*|[IVX]+|[A-H])[.)]?\s+", "", s.head.split(": ")[-1] if s.head else section).strip(" .:")
        if label and len(label.split()) <= 7 and "?" not in label and not re.fullmatch(r"(?:the )?(?:methods?|methodology|approach|overview|setup|set-?up|notation|details|motivation|"
                r"setting|general idea|main idea|procedure|discussion)", label, re.I) and re.match(r"[A-Z]", label) and not re.search(r"[\d=<>*∗@{}|]|\b(?:our|we)\b", label, re.I):
            parts.setdefault(label, []).append(s)
    out, asked = [], ev.q
    for order, (label, group) in enumerate(parts.items()):
        words = [w for w in re.findall(r"[^\W_]+", label.lower()) if w not in SMALL]
        if not words:
            continue
        ev.q = one = q.about([q._term(w) for w in words], words)
        best = None
        for i, s in enumerate(group[:9]):
            if s.good is None or not s.opens or s in ev.told or len(s.text.split()) > 46 or ev._again(s):
                continue
            after, cover = ev.next(s), one.cover(s.line)
            if after and after.goes_on:
                cover = max(cover, one.cover(after.line))
            worth = 1.3 * ev.defines(s) + .22 * len({x.lower() for x in SIGN["how"].findall(s.text)[:4]}) + cover + .7 - .12 * i + s.good + (.35 if i == 0
                    else 0) - .5 * bool(ANNOUNCES.match(s.text)) + .3 * bool(SIGN["why"].search(s.text)) - .05 * order
            best = max(best or (0, 0, None), (worth, -s.at, s), key=lambda x: x[:2])
        if best and best[0] >= 1.3:
            out.append((best[0], label, best[2]))
    ev.q = asked
    out = sorted(sorted(out, key=lambda x: -x[0])[:most], key=lambda x: x[2].at)
    return [(label, s) for _, label, s in out]


def _tell_tour(q, t, ev, doc, title, most=6):
    parts = tour(q, ev, doc, most)
    if len(parts) < 3:
        return False
    ev.told += [s for _, s in parts]
    lines = []
    for label, s in parts:
        run, after = [s], ev.next(s)
        if after and after not in ev.told and (after.goes_on or ev._tied(s, after)) and len(s.text.split()) + len(after.text.split()) < 68:
            run.append(after)
            ev.told.append(after)
        lines.append(f"- **{label if not label.isupper() else label.capitalize()}:** {t.join(run)}")
    t.blocks += [f"### {title}", "\n".join(lines)]
    return True


def _lead(ev):
    """The sentence in which the authors say what their paper does."""
    did = ev.sign("did", 1.0)
    name = lambda s: short_name(s.row["title"] or "").lower() if ":" in (s.row["title"] or "") else None
    return ev.pick(lambda s: did(s) + .6 * bool(OWN.match(s.text)) + .5 * bool(re.search(r"\b(?:propose|introduce|present)\b", s.text)) + .5 * bool(name(s) and name(s) in s.text.lower())
                   - 1.2 * bool(re.search(r"\b(?:also|further|additionally|in addition|finally|second)\b", s.text[:70], re.I)), n=1, need=0) \
        or ev.pick(lambda s: .8 * (zone(s.row["section"]) in ("abstract", "intro")) + max(0, .5 - .05 * s.at), n=2, need=0, run=2)


def _tell_summary(lib, q, t, ev, review=False):
    result, how, lead = ev.sign("result", .4), ev.sign("how", .25), _lead(ev)
    if not lead:
        return False
    t.say(lead, "What it claims" if review else None)
    start = lead[0].at
    t.say(ev.pick(lambda s: ev.sign("problem", .5)(s) + (.8 if s.at < start and start - s.at < 12 else 0)
            + .5 * (zone(s.row["section"]) in ("abstract", "intro")) - .9 * bool(SIGN["did"].search(s.text)), n=2, need=0, floor=1.2, run=2), "The problem")
    if not review and not _tell_tour(q, t, ev, lead[0].row["doc"], "How it works, part by part", 4 if q.simple else 6):
        t.say(ev.pick(lambda s: how(s) + .4 * bool(SIGN["did"].search(s.text)) + .7 * (zone(s.row["section"]) in ("method", "intro", "abstract")), n=3, need=0, floor=1.2, run=3),
                "How it works")
    if review:
        t.say(ev.pick(lambda s: ev.sign("data", .5)(s) + .3 * bool(re.search(r"\d", s.text)), n=2, need=0, floor=1.0), "What it was tested on")
    t.say(ev.pick(lambda s: result(s) + .6 * bool(re.search(r"\d", s.text)) + .5 if SIGN["found"].search(s.text)
            and not re.search(r"\b(?:recent|prior|previous|earlier|existing|other) (?:work|stud|approach|method|paper)|\bet al\b", s.text, re.I) else -1, n=4 if review else 2 if q.simple
            else 3, need=0, floor=1.2), "What they found")
    pictures = figures_of(lib, [lead[0].row["doc"]])
    if review:
        table = _results_table(q, pictures)
        if table:
            t.blocks.append("### The numbers to look at")
            _show(t, ev, table)
            _read_out(t, table)
    else:
        main = best_figure(q, pictures, overview=True)
        if main:
            t.blocks.append("### The main diagram")
            _show(t, ev, main)
    if q.simple and not review:
        return True
    if not t.say(ev.pick(ev.sign("limit", .7), n=4 if review else 2, need=0, floor=.9), "What the authors admit" if review else "Limits and next steps") and review:
        t.blocks.append("### What the authors admit\n\nLimits are not stated in the text I could read, so treat the claims with care.")
    return True


def _tell_shelf(lib, q, t):
    """Several papers side by side: what each of them does and what it found."""
    entries, t.many = [], False
    for doc in q.docs:
        ev = Evidence(q, read(passages(lib, [doc]), (), q.shelf.seen))
        did = _lead(ev)
        found = ev.pick(lambda s: ev.sign("result", .4)(s) + .6 * bool(re.search(r"\d", s.text)) if SIGN["found"].search(s.text) else -1, n=1, need=0, floor=1.2)
        if did:
            entries.append(f"- **{short_name(q.shelf.docs[doc]['title'])}:** " + " ".join(t.line(s) for s in did + found))
    t.blocks += [f"These are {len(entries)} papers. In short:", "\n".join(entries)] if entries else ["There is no readable text in these papers, so I cannot explain them."]


def digest(lib, doc):
    """One paper in five short answers -> {problem, method, data, results, limits}, each {text, source, page}."""
    shelf = Shelf.of(lib)
    q = Question("Summarise this paper", shelf, [doc])
    ev, out = Evidence(q, read(passages(lib, [doc]), (), shelf.seen)), {}
    early, late = (lambda s: zone(s.row["section"]) in ("abstract", "intro")), (lambda s: zone(s.row["section"]) in ("end", "results"))
    did, result, own = ev.sign("did", .9), ev.sign("result", .4), lambda s: bool(SIGN["own"].search(s.text))
    parts = dict( method=(lambda s: did(s) + .5 * bool(re.search(r"\b(?:propose|introduce|present|develop)\b", s.text)) + .4 * early(s), 0),
            problem=(lambda s: ev.sign("problem", .5)(s) + .7 * early(s) - .6 * bool(SIGN["did"].search(s.text)), 1.0),
            data=(lambda s: ev.sign("data", .5)(s) + .4 * bool(re.search(r"\d", s.text))
            + .4 * bool(re.search(r"\b(?:trained|evaluated?|tested|use[ds]?|collect\w*|contains?|consists?)\b", s.text)) + .6 * own(s), 1.7),
            results=(lambda s: result(s) + .6 * bool(re.search(r"\d", s.text)) + .3 * early(s) + .3 * late(s) + .5 * own(s) if SIGN["found"].search(s.text)
            and (own(s) or re.search(r"\d ?%|\bresults?\b|\bexperiments?\b", s.text)) and not re.search(r"\b(?:we|authors) find it\b", s.text) else -1, 1.6),
            limits=(lambda s: ev.sign("limit", .7)(s) + .7 * (zone(s.row["section"]) == "end") + .4 * bool(SIGN["own"].search(s.text)) - .7 * early(s), 1.5))
    for name, (value, floor) in parts.items():
        found = ev.pick(value, n=2, need=0, floor=floor, run=2)
        out[name] = dict(text=_without_marks(shelf, found), source=1, page=found[0].row["page"]) if found else dict(text="not stated", source=0, page=1)
    return {name: out[name] for name in ("problem", "method", "data", "results", "limits")}


def excerpt(lib, subject, rows, sign):
    """The one or two sentences in some passages that say most about a subject under one aspect, such as its limits. Empty when none does."""
    shelf = Shelf.of(lib)
    ev = Evidence(Question(subject or "this", shelf), read([r for r in rows if r["kind"] == "text"], (), shelf.seen))
    return _without_marks(shelf, ev.pick(ev.sign(sign, .6), n=2, need=0, floor=.9, run=2))


def _without_marks(shelf, sentences):
    t = Telling(shelf)
    return re.sub(r" \[\d+\](?=[.!?])", "", " ".join(t.join(run) for run in t.runs(sentences)))


def _tell_review(lib, q, t, ev):
    return _tell_summary(lib, q, t, ev, review=True)


def _tell_limits(lib, q, t, ev):
    own = lambda s: ev.sign("limit", .7)(s) + (.6 * bool(SIGN["own"].search(s.text)) if not q.words else 0) - (.8 if not q.words
            and zone(s.row["section"]) in ("intro", "abstract", "related") else 0)
    found = ev.pick(own, n=6, need=.55 if q.words else 0, floor=1.3 + (1.3 if q.words else 0), run=2, order=not t.many) or (not q.words
            and ev.pick(ev.sign("limit", .7), n=4, need=0, floor=1.3, run=2))
    if not found:
        if q.words:
            return False
        t.blocks.append("Limits are not stated in the text I could read. The authors may discuss them in words I did not recognise, so look at the conclusion yourself.")
        return True
    t.blocks.append("These are the limits and open points that the papers name:" if t.many else "These are the limits and open points that the authors name themselves:")
    if t.many:
        t.blocks.append("\n".join(f"- **{short_name(s.row['title'])}:** {t.line(s)}" for s in found))
    else:
        t.say(found, bullets=True)
    return True


def _results_table(q, rows):
    good = [r for r in rows if r["meta"]["kind"] == "Table" and r["meta"]["caption"]]
    score = lambda r: q.cover(line_of(r["meta"]["caption"])) * bool(q.words) + len(set(re.findall(r"\b(?:results?|performance|accuracy|scores?|rates?|achiev\w+|better|compar\w+|"
            r"outperform\w*|success)\b", r["meta"]["caption"].lower()))) + .5 * bool(r["meta"]["mentions"]) - .03 * r["page"]
    return max(good, key=score, default=None)


def _examples(q, ev):
    inside = lambda s: .8 if re.search(r"\b(?:for example|for instance|as an example)\b", s.text, re.I) else -1
    about = lru_cache(None)(lambda text: q.cover(line_of(text)) >= .9)       # an example need not repeat the name, when its passage is about the thing
    close = lambda s: ev.sign("example", 1.0)(s) + .5 * (zone(s.row["section"]) in ("abstract", "intro")) if SIGN["example"].search(s.text) and about(s.row["text"]) else -1
    return ev.pick(ev.sign("example", 1.0), n=6, need=.6, floor=3.0, run=4) or ev.pick(inside, n=2, need=.8, floor=3.0) or ev.pick(close, n=4, need=0, run=3)


def _tell_example(lib, q, t, ev):
    """An example from the papers. When they give none, that is said, and the thing itself is explained."""
    found = _examples(q, ev)
    if found:
        t.say(found)
        _add_figure(lib, q, t, ev, list({s.row["doc"] for s in found}))
        return True
    one = q.docs and len(q.docs) == 1
    q.note = f"I found no example of {q.phrase or 'this'} in {'this paper' if one else 'your papers'}. This is what {'it says' if one else 'they say'} about it."
    return _tell_thing(lib, q, t, ev)


def _tell_results(lib, q, t, ev):
    value = lambda s: ev.sign("result", .4)(s) + .8 * bool(re.search(r"\d+(?:\.\d+)?",
            s.text)) + .5 * bool(re.search(r"\boutperform|\bachiev|\bstate.of.the.art|\bfind that|\bfound that|\bshow that", s.text))
    lead = ev.pick(value, n=1, need=.5 if q.words else 0)
    if not lead:
        return False
    t.say(lead)
    main = lead[0].row["doc"]
    t.say(ev.pick(value, n=4, need=.45 if q.words else 0, floor=1.5 + (1.4 if q.words else 0), docs=[main]), "The results in more detail", bullets=True)
    table = _results_table(q, figures_of(lib, [main]))
    if table:
        t.blocks.append("### In the table")
        _show(t, ev, table)
        _read_out(t, table)
    t.say(ev.pick(ev.sign("limit", .7), n=2, need=.4 if q.words else 0, floor=1.0 + (1.3 if q.words else 0), docs=[main]), "Keep in mind")
    return True


def _tell_data(lib, q, t, ev):
    value = lambda s: ev.sign("data", .55)(s) + .5 * bool(re.search(r"\d", s.text)) + .5 * bool(re.search(r"\b(?:trained|evaluated?|tested|use[ds]?|collect\w*)\b",
            s.text)) + .4 * bool(re.search(r"\b[A-Z]{2,}|\b[A-Z]\w+ (?:[A-Z]|\d)", s.text[3:]))
    found = ev.pick(value, n=5, need=.5 if q.words else 0, floor=1.4 + (1.4 if q.words else 0))
    return bool(found) and (t.say(found[:1]), t.say(found[1:], "In more detail", bullets=True)) and True


def _tell_compare(lib, q, t, ev):
    if not q.sides:
        return False
    sides = [[q._term(w) for w in side] for side in q.sides]
    has = lambda s, terms: q.cover(s.line, terms) >= .7
    for side, terms, other in zip(q.sides, sides, sides[::-1]):
        one = q.about(terms, side)
        rows, rank = gather(lib, one)
        about = Evidence(one, read([r for r in rows if r["kind"] == "text"], (), q.shelf.seen), rank)
        about.told = ev.told
        t.say(about.pick(lambda s: 2.2 * about.defines(s) + .2 * len(set(SIGN["how"].findall(s.text)[:3])) - .9 * has(s, other) - .6 * bool(SIGN["did"].search(s.text)), n=2, need=.7,
                floor=-9, run=2), _subject(q, side))
        ev.told = about.told
    for s in ev.all:
        s.cover = q.cover(s.line)
    t.say(ev.pick(lambda s: ev.sign("compare", .6)(s) if has(s, sides[0]) and has(s, sides[1]) else -1, n=3, need=.55, floor=2.8), "How they differ")
    return bool(t.sources)


# ---- the paper itself

PERSON = re.compile(r"((?:[A-ZÀ-ÞŁŠŽ][\w.’'-]*|(?<=\s)[a-zà-ÿ][\w’'-]+)(?: (?:de|van|von|der|la|le|el|al|bin|[A-ZÀ-ÞŁŠŽ][\w.’'-]*)){1,3})\s*(?:[∗*†‡§¶♠♢♣⋆]|\d(?:[,\s]|$))")
PLACE_NAME = re.compile(r"universit|institut|google|research|brain|deepmind|openai|anthropic|microsoft|meta\b|facebook|berkeley|college|school|lab|department|center|centre|team|inc\b|"
        r"corp|abstract|conference|proceedings|usa|china|san |new york", re.I)


def _tell_about(lib, q, t):
    """Who wrote it, when, where, how long it is, what it is called: read from the first page, or said that it is not there."""
    d = q.shelf.docs[q.docs[0]]
    name, first, file = short_name(d["title"]), [r for r in passages(lib, [d["id"]]) if r["page"] == 1], lib.rows("select file from docs where id=?", d["id"])[0]["file"] or ""
    page = lib.rows("select id, section, text from items where doc=? and page=1 and kind='text' order by id", d["id"])
    top = []
    for r in page:          # everything above the abstract
        if re.match(r"\W*abstract", r["section"] or "", re.I):
            break
        top.append(f"{r['section'] or ''}\n{r['text']}" if r["section"] and r["section"].strip().lower() != d["title"].strip().lower() else r["text"])
        if len(top) == 3:
            break
    top, whole = mend("\n".join(top))[:1500], mend("\n".join(r["text"] for r in page))
    at = f" [{t.cite(first[0])}]" if first else ""
    if q.asks == "title":
        t.blocks.append(f"The title is “{d['title']}”{at}.")
    elif q.asks == "pages":
        n = lib.rows("select sum(json_extract(meta,'$.kind')='Table') tables, count(*) n from items where doc=? and kind='figure'", d["id"])[0]
        tables = n["tables"] or 0
        t.blocks.append(f"“{name}” has {d['pages']} pages{at}. I found {n['n'] - tables} pictures and {tables} tables in it{at}.")
    elif q.asks == "who":
        clean = re.sub(r"\{[^}]*\}@\S+|\S+@\S+|https?://\S+", " ; ", top)
        people = [re.sub(r"\s+", " ", m[1]).strip(" .,") for m in PERSON.finditer(clean)]
        people = list(dict.fromkeys(p for p in people if not PLACE_NAME.search(p) and all(w[0].isupper() or w in ("de", "van", "von", "der", "la", "le", "el", "al", "bin") or i == 0 for i,
                w in enumerate(p.split())) and p.lower() not in d["title"].lower()))
        if len(people) > 1:
            t.blocks.append(f"The first page of “{name}” names {len(people)} people{at}:")
            t.blocks.append("\n".join(f"- {p[:1].upper() + p[1:]}{at}." for p in people[:20]))
            q.note = "Read from the first page. Names the PDF stores in an unusual way can be missing."
        else:
            words = re.sub(r"\s*;\s*(?:;\s*)*", "; ", re.sub(r"\s+", " ", clean)).strip(" ;")[:320]
            t.blocks.append(f"I could not tell the names apart from the rest of the first page. It begins with these words: “{words}”{at}." if len(words) > 20
                    else f"The source does not answer this. I found no names on the first page of “{name}”.")
    else:
        lines = [re.sub(r"\s+", " ", l).strip() for l in re.split(r"\n|(?<=[.])\s+(?=[A-Z0-9])", whole) if re.search(r"\b(?:19|20)\d\d\b", l)
                and re.search(r"conference|proceedings|published|journal|arxiv|symposium|workshop|copyright|©|accepted|volume|vol\.|ICLR|NeurIPS|NIPS|ICML|USENIX|submitted|updated|"
                r"version|(?:january|february|march|april|may|june|july|august|september|october|november|december)", l, re.I)]
        year = re.search(r"\b((?:19|20)\d\d)\b", file)
        if lines:
            t.blocks.append(f"The first page of “{name}” says: “{lines[0][:260].rstrip('.')}”{at}.")
        elif year and q.asks == "when":
            t.blocks.append(f"The first page does not say it. The name of the file, “{file}”, has the year {year[1]} in it{at}.")
        else:
            t.blocks.append(f"The source does not answer this. The first page of “{name}” gives no {'date' if q.asks == 'when' else 'journal or conference'}.")
    return True


def _tell_parts(t, ev, sentences, part_of, title=None, most=9):
    """What each part says, in the order of the paper."""
    groups = {}
    for s in sentences:
        groups.setdefault(part_of(s), []).append(s)
    worth = lambda s: s.good + .25 * len({x.lower() for x in SIGN["how"].findall(s.text)[:4]}) + .3 * bool(SIGN["why"].search(s.text)) + .3 * bool(OWN.match(s.text)
            or SIGN["did"].search(s.text)) - .9 * bool(ANNOUNCES.match(s.text))
    few, lines = len(groups) < 3, []
    for key, group in list(groups.items())[:most]:
        best = sorted((s for s in group[:14] if s.good is not None and s.opens and s not in ev.told and len(s.text.split()) < 50), key=lambda s: .06 * group.index(s) - worth(s))[:5 if few
                else 2]
        told = sorted(best, key=lambda s: s.at)
        ev.told += told
        if told and few:
            t.say(told, key if len(groups) > 1 and key != title else None)
        elif told:
            lines.append(f"- **{key}:** " + " ".join(t.join(r) for r in t.runs(told)))
    if lines:
        t.blocks.append("\n".join(lines))
    return bool(lines) or few


def _tell_equation(lib, q, t):
    """The words around a formula. The formula itself loses its roots and fractions when the PDF is read, and that is said."""
    number = q.equation[1]
    for r in passages(lib, q.docs):
        text = mend(r["text"])
        m = next((m for m in re.finditer(rf"(?:^|(?<=[\s:,.]))([^\n]{{0,160}}[=≤≥∼∝][^\n]{{0,160}}?)\s\({re.escape(number)}\)(?=\s|$)", text) if len(MATH.findall(m[1])) or "=" in m[1]),
                None)
        if not m:
            continue
        lead = re.split(r"(?<=[.!?:])\s+(?=[A-Z][\w(]*\s*[(=]|[A-Za-z]{1,3}\s*[=(])", m[1])[-1].strip()
        before = [polish(x) for x, _ in split(text[:m.start(1) + m[1].rfind(lead)], q.shelf.seen)][-2:]
        after = [x for x, _ in split(text[m.end():], q.shelf.seen)][:3]
        at = f"[{t.cite(r)}]"
        t.blocks.append(f"### Equation {number}")
        told = [x.rstrip(".:") for x in before if len(x.split()) > 3]
        if told:
            t.blocks.append(" ".join(f"{plain(x, q.shelf.seen)} {at}." for x in told))
        t.blocks.append(f"As the text of the PDF gives it: **{re.sub(r'[*]+', '·', lead)[:200]}** {at}.")
        told = [plain(polish(x), q.shelf.seen).rstrip(".:") for x in after if quality(polish(x)) is not None or re.match(r"\W*where\b", x)]
        if told:
            t.blocks += ["### What comes right after it", " ".join(f"{x[:1].upper() + x[1:]} {at}." for x in told)]
        q.note = f"I read formulas as plain text, so roots, fractions and small letters can be lost. Compare it with page {r['page']} of the paper."
        return True
    t.blocks.append(f"The source does not answer this. I found no equation numbered {number} in the text of “{short_name(q.shelf.docs[q.docs[0]]['title'])}”. Formulas that are stored as "
            f"pictures cannot be read.")
    return True


def _tell_section(lib, q, t):
    """One section of a paper: what it is about, then its parts in order."""
    number = q.section[1]
    rows = [r for r in passages(lib, q.docs) if re.match(rf"\W*{re.escape(number)}(?:\.\d+)*[.)]?\s", r["section"] or "")]
    name = short_name(q.shelf.docs[q.docs[0]]["title"])
    if not rows and "." in number:          # "3.2" often stands inside the text of section 3
        for r in passages(lib, q.docs):
            text, m = r["text"], re.search(rf"(?:^|\n|(?<=[.!?:)])\s)\s*{re.escape(number)}\.?\s+(?=[A-Z])", r["text"])
            if not rows and not m or (rows and r["section"] != rows[0]["section"]):
                if rows:
                    break
                continue
            text = text if rows else text[m.start():].lstrip()
            end = re.search(rf"(?:\n|(?<=[.!?:)])\s)\s*(?!{re.escape(number)}(?:\.\d|\.?\s))\d+(?:\.\d+)+\.?\s+(?=[A-Z][a-z])", text)
            rows.append(dict(r, text=text[:end.start()] if end else text))
            if end:
                break
    if not rows:
        have = list(dict.fromkeys(r["section"] for r in passages(lib, q.docs) if re.match(r"\W*\d+[.)]?\s+[A-Z]", r["section"] or "")))
        t.blocks.append(f"The source does not answer this. I found no section {number} in “{name}”." + (f" Its sections are: {'; '.join(have[:12])}." if have else ""))
        return True
    ev = Evidence(q, read(rows, (), q.shelf.seen))
    title = re.sub(r"^\W*[\d.]+\)?\s+", "", rows[0]["section"])
    if not re.match(rf"\W*{re.escape(number)}\b", rows[0]["section"]):
        title = next((s.head.split(": ")[0] for s in ev.all if s.head), title)
    t.blocks.append(f"### Section {number}: {title}")
    _tell_parts(t, ev, ev.all, lambda s: s.head.split(": ")[-1] if s.head else re.sub(r"^\W*[\d.]+\)?\s+", "", s.row["section"] or ""), title)
    pages = {r["page"] for r in rows}
    for r in [r for r in figures_of(lib, q.docs) if r["page"] in pages and r["meta"]["caption"]
            and any(re.search(rf"\b{r['meta']['kind'][:3]}\w*\.?\s*{re.escape(r['meta']['number'] or '-')}\b", x["text"]) for x in rows)][:2]:
        t.blocks.append("### In the diagram" if r["meta"]["kind"] != "Table" else "### In the table")
        t.picture(r)
        t.blocks.append(t.caption(r))
    return bool(t.sources)


# ---- pictures

def _said_about(ev, row):
    """What the authors write about a picture: the sentences that name it, with the sentence before when they lean on it."""
    word = {"Figure": r"fig(?:ure|\.)?", "Table": r"table"}.get(row["meta"]["kind"], row["meta"]["kind"].lower())
    if not row["meta"]["number"]:
        return []
    pat, out = re.compile(rf"\b{word}\s*{re.escape(row['meta']['number'])}(?![\d.]*\d)", re.I), []
    for s in ev.all:
        if s.row["doc"] == row["doc"] and s.good is not None and pat.search(s.raw) and s not in ev.told:
            before = ev.all[s.at - 1] if s.at else None
            # "... follows this architecture, shown in Figure 1": the picture says which
            if not s.opens and re.match(r"(?:This|These|Those|It|They|Its|Their|Such|Both|Here|There)\b", s.text):
                if not (before and before.good is not None and before.opens and before.row["id"] == s.row["id"] and before not in ev.told):
                    continue
                out.append(before)
            out.append(s)
    out = list(dict.fromkeys(out))[:4]
    ev.told += out
    return out


SIDE = r"(left|right|top|upper|bottom|lower)(?:[- ]?hand)?"
PLACE = r"(?:half|halves|parts?|sides?|panels?|columns?|rows?|stacks?|blocks?|portions?|sections?|plots?|images?|pictures?)"
ASKED_SIDE = re.compile(rf"\b(?:(?:shown |drawn |there |seen )?(?:on|at|in) )?(?:the |its |that )?{SIDE} {PLACE}\b(?: (?:of|in) (?:(?:the|this|that) )?(?:fig(?:ure)?\.? ?\d+|picture|"
        rf"diagram|figure|drawing|image|it))?|\b(?:shown |drawn |there |seen )?(?:on|at) the {SIDE}(?=\W*$|\W+(?:do|does|is|mean|for)\b)", re.I)


def sides_of(row, sentences):
    """What stands left and right, or above and below, in a picture, when its caption or the text says so. -> {side: (thing, sentence or None)}"""
    alike, out = dict(upper="top", lower="bottom"), {}

    def add(side, thing, s):
        thing = re.split(r"\b(?:both|for|of|in|with|by|as|to|between)\b",
                thing)[-1] if s else re.split(r"\s+(?:consists?|is|are|shows?|illustrates?|depicts?|of|with|for|where|in|on|by|that|which)\b|[,:;.]", thing)[0]
        thing = re.sub(r"^\W*(?:(?:the|an?)\s+)?|\W+$", "", thing.strip(), flags=re.I)
        if re.search(r"[A-Za-z]{3}", thing) and len(thing.split()) <= 6:
            out[alike.get(side.lower(), side.lower())] = (thing, s)
    m = re.match(r"\W*\(?(left|top)[):]+\s*(.+?)[.;,]?\s*\(?(right|bottom)[):]+\s*(.+)", row["meta"]["caption"] or "",
            re.I | re.S) or re.search(r"((?:[\w-]+ ){1,5})\((left|top)\) (?:and|vs\.?|versus|or) ((?:[\w-]+ ){1,5})\((right|bottom)\)", row["meta"]["caption"] or "", re.I)
    if m:
        a, b = ((m[1], m[2]), (m[3], m[4])) if m[1].lower() in ("left", "top") else ((m[2], m[1]), (m[4], m[3]))
        add(*a, None), add(*b, None)
    if not out and row["meta"]["number"]:
        named = re.compile(rf"((?:[\w-]+ ){{1,6}})and ((?:[\w-]+ ?){{1,5}}?),? (?:(?:are|is) )?(?:\w+ed |shown |drawn |given )?(?:in|on|at) the {SIDE} and {SIDE}(?: {PLACE})?(?: (?:of|"
                rf"in))? (?:Figure|Fig\.)\s*{re.escape(row['meta']['number'])}\b,? respectively", re.I)
        for s in sentences:
            m = named.search(s.raw) if s.row["doc"] == row["doc"] else None
            if m:
                add(m[3], m[1], s), add(m[4], m[2], s)
                break
    return out if len(out) == 2 else {}


def at_side(lib, shelf, text, docs, before):
    """"What does the left part do?" -> (the question about what stands there, the paper, the sentence to begin with, the picture), else None."""
    m, before = ASKED_SIDE.search(text), before or {}
    number = re.search(r"\bfig(?:ure)?\.?\s*(\d+(?:\.\d+)*)", text, re.I)
    if not m or not (number or before.get("figure")):
        return None
    where = docs or (before.get("docs") if not number or before.get("docs") else None) or None
    rows = figures_of(lib, where)
    row = next((r for r in rows if (r["meta"]["number"] == number[1] and r["meta"]["kind"] == "Figure" if number else r["id"] == before["figure"])), None)
    if not row:
        return None
    word = (m[1] or m[2]).lower()
    word, name = dict(upper="top", lower="bottom").get(word, word), name_of(row) or "the picture"
    found = sides_of(row, read(passages(lib, [row["doc"]]), (), shelf.seen)).get(word)
    if not found:
        return f"explain figure {row['meta']['number']}" if row["meta"]["number"] else text, [row["doc"]], None, None, f"The paper does not say what stands on the {word} side of {name}, so here is the whole picture."
    thing, s = found
    asked = re.sub(r"^\W*(?:and|so|but|ok(?:ay)?|now)\b,?\s*", "", ASKED_SIDE.sub(f"the {thing}", text), flags=re.I).strip()
    if len(re.findall(r"\w+", asked)) <= len(thing.split()) + 3 and not re.search(r"\b(?:what|how|why|explain|describe)\b", asked, re.I) or re.search(r"\bwhat(?:’s|'s| is| are)\b", asked,
            re.I):
        asked = f"What does the {thing} do?"
    half = f"{'left' if word == 'left' else 'right' if word == 'right' else 'upper' if word == 'top' else 'lower'} half"
    return asked, [row["doc"]], row, (f"The {half} of {name} is the {thing}" if not thing[:1].isupper() else f"The {half} of {name} shows {thing}", s.row if s else row, s.raw if s
            else None), None


def _show(t, ev, row, full=False):
    t.picture(row)
    said = _said_about(ev, row)
    sides = sides_of(row, ev.all) if full else {}
    if sides and any(s for _, s in sides.values()):
        (a, (left, s)), (b, (right, _)) = sorted(sides.items(), key=lambda x: x[0] not in ("left", "top"))
        half = dict(left="left", right="right", top="upper", bottom="lower")
        t.blocks.append(f"{t.caption(row)} The {half[a]} half is the {left}, and the {half[b]} half is the {right} [{t.cite(s.row, s.raw)}].")
        t.say([x for x in said], "What the authors say about it")
        return
    t.blocks.append(" ".join([t.caption(row)] + ([t.join(r) for r in t.runs(said[:2])] if not full else [])))
    if full and said:
        t.say(said, "What the authors say about it")


def _read_out(t, row):
    """The highest and the lowest value of every column of a table."""
    found, n = extremes(row["meta"]["table"] or ""), t.cite(row)
    if found:
        t.blocks += ["### Reading the numbers", "\n".join(f"- **{name}:** highest is {top} ({who}), lowest is {low} ({whose}) [{n}]." for name, top, who, low, whose in found)]


def _add_figure(lib, q, t, ev, docs, near=None):
    if q.picture:
        return
    main = docs[0]
    if t.many and q.kind in ("what", "general", "how"):
        docs = list(dict.fromkeys(docs + [r["doc"] for r in t.sources if r["doc"]]))[:8]
    row = best_figure(q, [r for r in figures_of(lib, docs) if r["meta"]["kind"] == "Figure" and not any(mend(raw) in mend(r["meta"]["caption"]) for raw in q.skip)], page=near.row["page"]
            if near else None, main=main) if q.words else None
    if row:
        t.blocks.append("### In the diagram" if row["meta"]["kind"] != "Table" else "### In the table")
        _show(t, ev, row)


COLUMNS = {"meaning", "name", "type", "notes", "note", "total", "score", "value", "date", "source", "title", "yes", "true", "false", "none", "example", "examples", "other", "others"}


def _tell_figure(lib, q, t):
    """Explain one picture: its title, what the authors say about it, and what each named part in it does."""
    rows = figures_of(lib, q.docs)
    if q.number:
        kind = {"fig": "Figure", "tab": "Table", "alg": "Algorithm", "lis": "Listing"}[q.number[1][:3]]
        found = [r for r in rows if r["meta"]["kind"] == kind and r["meta"]["number"] == q.number[2]]
        if not found and q.docs and len(q.docs) == 1:
            have = [name_of(r) for r in rows if r["meta"]["number"]]
            t.blocks.append(f"{kind} {q.number[2]} is not stated among the pictures I could cut out of “{short_name(q.shelf.docs[q.docs[0]]['title'])}”. The pictures I do have: "
                    + (", ".join(have[:14]) if have else "none") + ".")
            ev = Evidence(q, read(passages(lib, q.docs), (), q.shelf.seen))
            t.say(_said_about(ev, dict(doc=q.docs[0], meta=dict(kind=kind, number=q.number[2]))), "What the text says about it")
            return True
        row = found[0] if len({r["doc"] for r in found}) == 1 else max(found, key=lambda r: (q.cover(line_of(f"{r['title']} {r['text']}")) if q.words else 0, q.shelf.docs[r["doc"]]["added"]
                or 0), default=None)
    else:
        page = re.search(r"\bpage (\d+)\b", q.text)
        there = [r for r in rows if page and r["page"] == int(page[1])]
        row = best_figure(q, there) or (there[0] if there else None) or best_figure(q, rows, overview=True) or best_figure(q, rows)
    if not row:
        return False
    if q.skip:              # "tell me more" about a picture: about what it shows
        words = [w for w in re.findall(r"[^\W_]+(?:-[^\W_]+)*", re.split(r"(?<=[.!?])\s", row["meta"]["caption"] or q.phrase)[0].lower()) if w not in SMALL and w not in FILLER
                and w not in ("left", "right", "top", "bottom")][:5]
        one = q.about([q._term(w) for w in words], words)
        ev = Evidence(one, read(passages(lib, [row["doc"]]), (), q.shelf.seen))
        if not t.say(ev.pick(lambda s: ev.sign("how", .3, False)(s) + ev.sign("why", .3, False)(s) + ev.defines(s), n=6, need=.45, floor=2.0, run=3)):
            t.blocks.append(f"I have already told you what the paper says about {name_of(row) or 'this picture'}. Ask about one part of it, and I will look there.")
        return True
    ev = Evidence(q, read(passages(lib, [row["doc"]]), (), q.shelf.seen))
    _show(t, ev, row, full=True)
    if row["meta"]["kind"] != "Figure":
        _read_out(t, row)
        return True
    names, drawing = parts_of(row["image"])
    known = [n for n in names if all(q.shelf.seen(w) >= 3 for w in re.findall(r"[A-Za-z]{3,}", n))]
    told, used = {}, set()
    action = re.compile(r"\bto (?:convert|turn|map|compute|combine|produce|predict|normali[sz]e|prevent|allow|obtain|get|project|transform|select|decide|filter|store|generate|detect)\b")
    for n in sorted(known, key=lambda n: -len(n.split())) if drawing else []:
        words = [w for w in re.findall(r"[^\W_]+", n.lower()) if w not in SMALL and len(w) > 2]
        if not words or len(used) >= 9 or set(words) <= COLUMNS or any(set(stems(n)) <= u for u in used):
            continue
        ev.q = one = q.about([q._term(w) for w in words], words)
        best, head, since = (3.4, None), None, 0
        for s in ev.all:
            since, head = since + 1 if s.head == head else 0, s.head
            if s.good is None or not (s.opens or ALONE.match(s.text)) or s.text[-1] == "?" or len(s.text.split()) > 46 or (s not in told and (s in ev.told or ev._again(s))):
                continue
            titled = bool(s.head) and one.cover(line_of(s.head.split(": ")[-1])) > .9
            own = max(one.cover(s.line), .96 if titled and since < 5 and s not in told else 0)
            if own < .95:
                continue
            here = s.row["page"] <= row["page"] <= (s.row["page_end"] or s.row["page"])
            others = sum(x != n and line_of(x) in s.line for x in known)            # a sentence that names several parts of the drawing is about the drawing
            worth = (3 * own + 1.0 * (line_of(n) in s.line) + .6 * titled + .6 * here + .3 * min(3, others) + s.good + 1.6 * ev.defines(s) + .2 * len(SIGN["how"].findall(s.text)[:3])
                    + .3 * bool(SIGN["why"].search(s.text)) + .5 * bool(action.search(s.text)) - dict(back=2, related=.8).get(zone(s.row["section"]), 0))
            best = max(best, (worth, s), key=lambda x: x[0])
        if best[1]:
            used.add(frozenset(stems(n)))
            told.setdefault(best[1], []).append(n)
            ev.told += [best[1]] if best[1] not in ev.told else []
    if told:
        t.blocks.append("### The parts, one by one")
        parts = sorted((min(names.index(n) for n in group), sorted(group, key=names.index), s) for s, group in told.items())
        same = lambda group, s: re.sub(rf"^{re.escape(group[0])}:\s+(?=\w)", "", t.line(s), flags=re.I)          # "AutoDAN: AutoDAN: A method ..."
        t.blocks.append("\n".join(f"- **{' and '.join(filter(None, [', '.join(group[:-1]), group[-1]]))}:** {same(group, s)}" for _, group, s in parts))
    rest = [n for n in known if not any(set(stems(n)) <= u for u in used)]
    if drawing and rest and told:
        t.blocks.append(f"Also printed in the picture: {', '.join(rest[:12])} [{t.cite(row)}].")
    elif not told and known:
        t.blocks.append(f"Words printed in the picture: {', '.join(known[:14])} [{t.cite(row)}].")
    return True


def _tell_figures(lib, q, t):
    rows = [r for r in figures_of(lib, q.docs) if r["meta"]["caption"] and r["image"] and (not q.words or q.cover(line_of(r["meta"]["caption"])) >= .6)]
    kind = "Table" if re.search(r"\btables?\b", q.text, re.I) and not re.search(r"figure|diagram|image|picture", q.text, re.I) else "Figure" if not re.search(r"\btables?\b", q.text,
            re.I) else None
    rows = [r for r in rows if not kind or r["meta"]["kind"] == kind][:8]
    if not rows:
        t.blocks.append("I found no matching pictures with a title in " + (f"“{short_name(q.shelf.docs[q.docs[0]]['title'])}”" if q.docs and len(q.docs) == 1 else "your papers") + ".")
        return
    t.blocks.append(f"Here {'is the picture' if len(rows) == 1 else f'are {len(rows)} pictures'} that match" + ("es:" if len(rows) == 1 else ":") if q.words
            else "These are the pictures in the paper, in order:")
    for r in rows:
        t.picture(r)
        t.blocks.append(t.caption(r))


MEANS = re.compile(r"^(?:An? |The )?(?P<term>[A-Za-z][\w-]+(?: [\w-]+){0,2}?)(?:,? sometimes called [\w -]+,?)?(?: ?\([A-Z][\w-]+\))?,? (?:is an?|is the(?! (?:most|best|only|first|same|"
        r"last|main|key))|are|refers? to|means|(?:can|may) be (?:described|defined|seen|thought of) as)\s")


def _words_to_know(q, t, ev, most=2):
    """Short definitions, in the paper's own words, of terms the answer has just used."""
    told, asked, found = t.text().lower(), set(stems(f"{q.phrase} {q.text}")), {}
    docs = {r["doc"] for r in t.sources}
    for s in ev.all:
        m = MEANS.match(s.text) if s.good is not None and s.good > -.3 and s.row["doc"] in docs and s not in ev.told and 8 <= len(s.text.split()) <= 34 and not re.search(r"\b(?:we|our|this|these|better|more|"
                r"used|shown|very|not)\b", s.text[:90], re.I) else None
        term = m["term"] if m else ""
        words = term.lower().split()
        if m and (len(words) > 1 or "-" in term) and not any(w in SMALL or w in FILLER for w in words) and not set(stems(term)) <= asked and not re.search(r"\d",
                term) and re.search(rf"\b{re.escape(term.lower())}s?\b", told) and not zone(term):
            one = q.about([q._term(w) for w in words], words)
            ev.q, keep = one, ev.q
            if ev.defines(s) >= 1 and stem(words[-1]) not in {stem(k.split()[-1]) for k in found}:
                found.setdefault(term.lower(), (q.shelf.seen(term), s))
            ev.q = keep
    best = sorted(found.items(), key=lambda x: -x[1][0])[:most]
    if best:
        ev.told += [s for _, (_, s) in best]
        t.blocks += ["### Words to know", "\n".join(f"- **{term[:1].upper() + term[1:]}:** {t.line(s)}" for term, (_, s) in best)]


def starters(lib, most=4):
    """Questions to begin with that this library can answer: about the paper added last, and about what its papers explain most often."""
    shelf = Shelf.of(lib)
    if not shelf.docs:
        return []
    if not hasattr(shelf, "starters"):
        last = max(shelf.docs.values(), key=lambda d: d["added"] or 0)
        name, main, topics = short_name(last["title"]), best_figure(Question("", shelf, [last["id"]]), figures_of(lib, [last["id"]]), overview=True), []
        for long in dict.fromkeys(shelf.long.values()):
            if len(long.split()) > 1 and not re.search(r"\b(?:conference|journal|institute|international|report|association|workshop)\b", long):
                papers = lib.rows("select count(distinct i.doc) n from words w join items i on i.id=w.rowid where w.words match ?", f'"{long}"')[0]["n"]
                topics += [(papers, shelf.seen(long), long)] if 3 <= papers <= .3 * len(shelf.docs) else []
        out, told = [f"Summarise “{name}”"] + ([f"Explain {name_of(main)} of “{name}”"] if main and main["meta"]["number"] else []), 0
        for _, _, long in sorted(topics, reverse=True)[:14]:
            found = told < 3 and _defined(lib, shelf, long)
            if found:
                told += 1
                single = ("an " if long[0] in "aeiou" else "a ") if re.search(r"\b(?:model|function|attack|policy|network|agent|system|problem|score|rate|method|game|process)$",
                        long) else ""
                out.append(f"What {'are' if re.search(r'[^sui]s$', long) else 'is'} {single}{long}?")
        shelf.starters = out
    return shelf.starters[:most]


def _defined(lib, shelf, name):
    """The sentence in which one of the papers says what this is, if there is one."""
    ids = [r["rowid"] for r in lib.rows("select rowid from words where words match ? order by bm25(words) limit 30", f'"{name}"')]
    ev = Evidence(Question(f"What is {name}?", shelf), read(passages(lib, None, ids), (), shelf.seen))
    return next((s for s in ev.all if s.good is not None and s.good > -.2 and ev.defines(s) >= 1), None)


def _next(lib, q, t, ev=None):
    """Three questions worth asking next, all of which the papers can answer: first the terms the reader has just met."""
    doc = next((r["doc"] for r in t.sources if r["doc"]), None)
    if not doc:
        return []
    one, told, out = q.docs and len(q.docs) == 1, t.text().lower(), []
    sentences = ev.all if ev else read(passages(lib, [doc]))
    asked = set(stems(f"{q.phrase} {q.text}"))
    terms, article, spelled = Counter(), {}, {}
    vague = re.compile(rf"^{STARTERS}|^(?:although|while|potential|possible|typical|common|advanced|recent|new|simple|several|good|better|best|human|key|main|proposed|resulting|following|"
            rf"goal|aim|result|reason|first|second|next|other|previous)\b", re.I)
    for s in sentences:
        m = s.good is not None and re.match(r"(An? |The |In )?([A-Za-z][\w-]+(?: [\w-]+){0,2}?)(?:\s*\([A-Z]\w+\))?,? (?:is|are|refers? to|can be described as|consists? of|allows?) ",
                s.text)
        if m and m[1] in ("A ", "An "):
            article[m[2].lower()] = m[1].lower()
        if m:
            spelled.setdefault(m[2].lower(), next((x[0] for x in re.finditer(rf"(?<=[a-z,] ){re.escape(m[2])}\b", t.text(), re.I)), m[2] if re.search(r"[A-Z]", m[2][1:]) else m[2].lower()))
        for term, worth in ([(m[2], 2)] if m else []) + ([(s.head.split(": ")[-1], .4)] if s.head else []):
            words = term.split()
            if 1 <= len(words) <= 4 and not words[0].lower().endswith("ing") and not any(w.lower() in SMALL or w.lower() in FILLER for w in words) and (len(words) > 1
                    or "-" in term) and not zone(term) and not set(stems(term)) <= asked and term.lower() in told and not re.search(r"\d", term) and not vague.match(term):
                terms[term.lower()] += worth
    for term, n in terms.most_common(2):
        if n >= 2 and q.shelf.seen(term) < max(60, .05 * q.shelf.texts):
            seen = [x[0] for x in re.finditer(rf"(?<=[a-z,] ){re.escape(term)}\b", t.text(), re.I)]           # "English constituency parsing", as the answer spells it
            out.append(f"What {'are' if re.search(r'(?<![siu])s$', term) else 'is'} {article.get(term, '')}{spelled.get(term) or (seen or [term])[0]}?")
    name, shown = short_name(q.shelf.docs[doc]["title"]), {r["id"] for r in t.figures}
    main = best_figure(q, [r for r in figures_of(lib, [doc]) if r["id"] not in shown and r["meta"]["number"] and r["meta"]["kind"] == "Figure"], overview=True)
    if one or len(name.split()) <= 4:
        of = "" if one else f" of {name}"
        out += [f"Explain {name_of(main)}{of}"] if main else []
        out += [f"What are the results{of}?"] if q.kind not in ("results", "review") else []
        out += [f"What are the limits{of}?"] if q.kind not in ("limits", "review") else []
    if q.kind not in ("summary", "review"):
        out.append(f"Summarise “{name}”")
    easy = [EASIER] if q.kind in ("what", "how", "why", "general", "summary", "section") and not q.simple and t.long(90) else []
    if q.simple and ev and q.words and q.kind != "example" and _examples(q, ev):
        easy = ["Give me an example"]
    return (easy + out)[:3]
