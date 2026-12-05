"""Focused smoke tests for the V6 rule engine. These are developer-authored checks, not validation data."""
import re, hashlib
from typing import Any, Dict, List, Tuple

_FOLD = str.maketrans({"ə":"e","ı":"i","ö":"o","ü":"u","ş":"s","ç":"c","ğ":"g","’":"'","‘":"'"})
def fold(x): return str(x or '').lower().translate(_FOLD)
def _sentence_spans(text):
    return [(m.start(),m.end(),m.group(0).strip()) for m in re.finditer(r'[^.!?\n]+[.!?]*', text) if m.group(0).strip()]
def sha256_text(x): return hashlib.sha256(x.encode()).hexdigest()
def detect_language(x): return 'en'
def detect_pii(x): return []
def assess_crisis(x): return {'flagged':False}
TOKEN_RE=re.compile(r"[a-z0-9']+")
STIGMA_GENERIC_RX=re.compile(r'\b(?:weak|weakness|dangerous|unreliable|incapable|stereotypes?|discrimination|judged)\b',re.I)
STIGMA_SELF_RX=re.compile(r'\b(?:ashamed|worthless|burden)\b',re.I)
THEME_RX={}
POS_EN={'courage','empathy','recovery','respectful','support'}
NEG_EN_LEX={'fear','weak','dangerous','shame','harmful'}
POS_AZ=(); NEG_AZ=()

src=open('/mnt/data/neurometric_v6/app.py',encoding='utf-8').read()
start=src.index('V6_VERSION = "6.0"')
end=src.index('\ndef render_story_builder()',start)
exec(src[start:end],globals())

TEST1='''A recent study has highlighted the growing influence of social media on public perceptions of mental health. While some online discussions describe people experiencing depression as weak or incapable, mental health professionals argue that these stereotypes are misleading and harmful.

One university student explained that she had hidden her anxiety for years because she feared being judged by her classmates. After watching a documentary featuring people who openly discussed their recovery journeys, she decided to seek professional support. She now believes that asking for help is a sign of courage rather than weakness.

However, researchers warn that not all media representations are constructive. Sensational headlines can reinforce fear, while personal recovery stories may encourage empathy, understanding, and earlier help-seeking. The challenge is to create media environments where people are represented with dignity rather than reduced to their mental health conditions.'''
TEST2='''A newspaper reported that a local commentator had described people with depression as dangerous, unreliable, and incapable of contributing to society. The article did not support these claims; instead, it questioned why such language continues to appear in public discussions.

Interestingly, several readers interpreted the headline as evidence that people with mental health conditions should be avoided. Others argued that the article was actually challenging discrimination. One reader wrote, “I used to believe that asking for psychological support meant someone was weak, but I no longer think that way.”

The report also included a recovery story, although it warned that a single personal experience cannot represent everyone. Researchers emphasized that responsible journalism should avoid sensationalism, distinguish opinion from evidence, and portray people with mental health conditions as individuals rather than stereotypes.'''
for i,t in enumerate([TEST1,TEST2],1):
    a=analyze_story_text(t)
    print(f'TEST{i}: {a["stigma_direction"]} | {a["author_stance"]} | reversals={a["belief_reversals_detected"]} | crit={a["editorial_critical_sentences"]} | endorse={a["editorial_endorsing_sentences"]}')
    for row in a['sentence_stances']:
        if row['reversal_detected'] or row['stance']!='none': print(' ',row['stance'],row['temporal_status'],row['sentence'][:110])
assert analyze_story_text(TEST1)['stigma_direction']=='critical / anti-stigma'
assert analyze_story_text(TEST2)['stigma_direction']=='critical / anti-stigma'
REV='I used to believe that people who seek therapy are weak, but I no longer think that way.'
a=analyze_story_text(REV)
assert a['belief_reversals_detected']==1 and 'possible self-directed stigma' not in a['stigma_direction']
print('PASS: two supplied examples and explicit belief-reversal check (synthetic smoke tests only).')

# Additional edge cases: explicit endorsement, attributed quotation, current self-reference.
ENDORSE='People with depression are dangerous and should be avoided.'
ATTRIBUTED='A commentator said that people with depression are dangerous.'
SELF='I feel ashamed and weak because I need psychological support.'
assert analyze_story_text(ENDORSE)['stigma_direction'] == 'potentially endorsing'
assert analyze_story_text(ATTRIBUTED)['stigma_direction'] == 'stigma reported or mentioned; author stance unclear'
assert analyze_story_text(SELF)['stigma_direction'] == 'possible self-directed stigma'
print('PASS: explicit endorsement, reported speech, and current first-person cue checks (synthetic smoke tests only).')
