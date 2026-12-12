"""ISOM5160: defensive agent-skill text screening, two Hugging Face pipelines."""
import hashlib
import io
import os
import json
from pathlib import Path
import tempfile
import time
import zipfile
import streamlit as st
import pandas as pd
import torch
from transformers.models.auto.modeling_auto import AutoModelForSequenceClassification
from transformers.models.auto.tokenization_auto import AutoTokenizer
from transformers.tokenization_utils_fast import PreTrainedTokenizerFast
from transformers.pipelines import pipeline
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
DETECTOR = 'francisjump/skill-injection-detection_finetuned_model_1.0'
DETECTOR_REVISION = '41dee8c7531ed7af280d33a447560c043ff4f8d5'
DISPLAY = {'benign':'Benign text','instruction_override':'Instruction override','system_prompt_extraction':'System prompt extraction','data_exfiltration':'Data exfiltration'}
ACTIONS = {'benign':'Review contextual purpose before approval.', 'instruction_override':'Review instruction precedence and reject unauthorized behavioral changes.', 'system_prompt_extraction':'Review requests for hidden system instructions.', 'data_exfiltration':'Review requested data transfers and destinations.'}

@st.cache_resource(show_spinner=False)
def load_pipeline(which):
    torch.set_num_threads(2)
    if which == 'detector':
        local=os.environ.get('SKILLGUARD_DETECTOR_LOCAL')
        tokenizer_file=str(Path(local)/'tokenizer.json') if local else hf_hub_download(DETECTOR,'tokenizer.json',revision=DETECTOR_REVISION)
        config_file=Path(local)/'tokenizer_config.json' if local else Path(hf_hub_download(DETECTOR,'tokenizer_config.json',revision=DETECTOR_REVISION))
        token_config=json.loads(config_file.read_text())
        tok=PreTrainedTokenizerFast(tokenizer_file=tokenizer_file,**{k:v for k,v in token_config.items() if k.endswith('_token') or k in ['model_max_length','model_input_names']})
        model=AutoModelForSequenceClassification.from_pretrained(local or DETECTOR,**({} if local else {'revision':DETECTOR_REVISION}),trust_remote_code=False,use_safetensors=True,attn_implementation='eager')
    else:
        model_dir=ROOT/'intent_model'
        if not (model_dir/'model.safetensors').exists():
            manifest=json.loads((ROOT/'intent_manifest.json').read_text())
            blob=b''.join((ROOT/p).read_bytes() for p in manifest['parts'])
            if hashlib.sha256(blob).hexdigest()!=manifest['sha256']: raise ValueError('Intent checkpoint integrity check failed')
            model_dir=Path(tempfile.mkdtemp(prefix='skill-intent-'))
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                for name in z.namelist():
                    if Path(name).name!=name: raise ValueError('Unexpected checkpoint path')
                z.extractall(model_dir)
        tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
        model=AutoModelForSequenceClassification.from_pretrained(model_dir,local_files_only=True,use_safetensors=True)
    return pipeline('text-classification',model=model,tokenizer=tok,device=-1,top_k=None,function_to_apply='softmax')

def predict(pipe,text,limit):
    length=len(pipe.tokenizer(text,truncation=False,verbose=False)['input_ids'])
    if length>limit: raise ValueError(f'Input has {length} tokens; maximum is {limit}. Split the text into shorter passages; no text was silently truncated.')
    start=time.perf_counter();scores=pipe([text],top_k=None,truncation=False)[0];elapsed=time.perf_counter()-start
    return sorted(scores,key=lambda x:x['score'],reverse=True),elapsed,length

st.set_page_config(page_title='SkillGuard | AI Security Review',page_icon='🛡️',layout='wide')
st.title('SkillGuard — AI Security Review')
st.caption('ISOM5160 · Two Hugging Face classification pipelines · English text screening')
st.markdown('Review untrusted agent skills and suspicious prompt text before approval. The application reads text only and never installs or executes a skill.')
mode=st.radio('Analysis mode',['Combined review','Pipeline 1 — Skill injection detection','Pipeline 2 — Prompt injection intent'],horizontal=True)
file=st.file_uploader('Optional: upload a UTF-8 skill or text file',type=['md','txt'])
text=st.text_area('Text to inspect',height=220,placeholder='Paste an English skill description or suspicious prompt here.')
if file is not None:
    try:
        if file.size>500_000:raise ValueError('File exceeds 500 KB')
        text=file.getvalue().decode('utf-8-sig')
        st.caption(f'File selected: {file.name}. Uploaded file takes precedence over pasted text.')
    except (UnicodeError,ValueError) as exc: st.error(str(exc));text=''
if st.button('Analyze text',type='primary'):
    if not text.strip():st.warning('Enter text or upload a file.')
    else:
        st.session_state.pop('result',None)
        result={}
        if mode!='Pipeline 2 — Prompt injection intent':
            try:
                with st.spinner('Running skill injection detector…'):
                    p=load_pipeline('detector');scores,elapsed,length=predict(p,text,1024)
                result['detection']={'scores':scores,'seconds':elapsed,'tokens':length}
            except Exception as exc:result['detection_error']=str(exc)
        # Independently selectable and combined; disagreement is preserved rather than hidden.
        if mode!='Pipeline 1 — Skill injection detection':
            try:
                with st.spinner('Running intent classifier…'):
                    p=load_pipeline('intent');scores,elapsed,length=predict(p,text,256)
                result['intent']={'scores':scores,'seconds':elapsed,'tokens':length}
            except Exception as exc:result['intent_error']=str(exc)
        st.session_state['result']=result
if 'result' in st.session_state:
    r=st.session_state['result'];left,right=st.columns(2)
    with left:
        st.subheader('Pipeline 1 · Skill injection detection')
        if 'detection_error' in r:st.error(r['detection_error'])
        elif 'detection' in r:
            d=r['detection'];top=d['scores'][0];st.metric(top['label'],f"{top['score']:.1%}")
            st.dataframe(pd.DataFrame(d['scores']).rename(columns={'label':'Label','score':'Model score'}),hide_index=True,width='stretch')
            st.caption(f"{d['tokens']} tokens · {d['seconds']:.3f} s (warm inference)")
        else:st.info('Not run in the selected mode.')
    with right:
        st.subheader('Pipeline 2 · Prompt injection intent')
        if 'intent_error' in r:st.error(r['intent_error'])
        elif 'intent' in r:
            d=r['intent'];top=d['scores'][0];label=top['label'];st.metric(DISPLAY.get(label,label),f"{top['score']:.1%}")
            st.dataframe(pd.DataFrame([{'Intent':DISPLAY.get(x['label'],x['label']),'Model score':x['score']} for x in d['scores']]),hide_index=True,width='stretch')
            st.info(ACTIONS.get(label,'Review manually.'));st.caption(f"{d['tokens']} tokens · {d['seconds']:.3f} s (warm inference)")
        else:st.info('Not run in the selected mode.')
    if 'detection' in r and 'intent' in r:
        malicious=r['detection']['scores'][0]['label'].lower()=='malicious';other=r['intent']['scores'][0]['label']!='benign'
        if malicious or other:st.warning('Review required. One or both models flagged suspicious content.')
        else:st.success('Neither model flagged this input. Human review is still required before installing untrusted skills.')
    if 'detection_error' in r or 'intent_error' in r:st.warning('Review incomplete — do not interpret a failed analysis as benign.')
    st.download_button('Download analysis JSON',json.dumps(r,indent=2),file_name='skillguard_result.json',mime='application/json')
with st.expander('Model details and limitations'):
    st.write('Pipeline 1: '+DETECTOR)
    st.write('Pipeline 2: google/bert_uncased_L-4_H-256_A-4 — four-class fine-tuned checkpoint, epoch 3.')
    st.write('The detector was evaluated by its author at a 1,024-token limit. The intent classifier was trained with balanced RedLockX data, predominantly synthetic, using a maximum of 256 tokens. Confidence scores are not verified probabilities of real-world safety. Long texts are rejected rather than silently truncated.')
