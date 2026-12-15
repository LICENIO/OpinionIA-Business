import json,re
from pathlib import Path
import torch
from torch import nn

ASPECTOS={'AMBIENCE#GENERAL':'Ambiente','DRINKS#PRICES':'Precio de bebidas','DRINKS#QUALITY':'Calidad de bebidas','DRINKS#STYLE_OPTIONS':'Variedad de bebidas','FOOD#PRICES':'Precio de comida','FOOD#QUALITY':'Calidad de comida','FOOD#STYLE_OPTIONS':'Variedad de comida','LOCATION#GENERAL':'Ubicación','RESTAURANT#GENERAL':'Restaurante en general','RESTAURANT#MISCELLANEOUS':'Otros aspectos','RESTAURANT#PRICES':'Precio del restaurante','SERVICE#GENERAL':'Servicio y atención'}
POL={'positive':'Positivo','negative':'Negativo','neutral':'Neutral'}
class Recurrent(nn.Module):
    def __init__(self,vocab_size,nlabels,bidir=False):
        super().__init__(); self.embedding=nn.Embedding(vocab_size,128,padding_idx=0)
        self.lstm=nn.LSTM(128,96,batch_first=True,bidirectional=bidir)
        self.drop=nn.Dropout(.35); self.head=nn.Linear(96*(2 if bidir else 1),nlabels); self.bidir=bidir
    def forward(self,ids,length):
        x=self.embedding(ids); x=nn.utils.rnn.pack_padded_sequence(x,length.cpu(),batch_first=True,enforce_sorted=False)
        _,(h,c)=self.lstm(x); h=torch.cat([h[-2],h[-1]],dim=1) if self.bidir else h[-1]
        return self.head(self.drop(h))

def decode(scores,config,name):
    labels=config['labels']; enabled=config['enabled']
    if not (len(scores)==len(labels)==len(enabled)):
        raise ValueError('Dimensiones de puntuaciones, etiquetas y máscara incompatibles.')
    meta=config['metadata'][name]
    thresholds=meta.get('thresholds') or [meta['threshold']]*len(labels)
    if len(thresholds)!=len(labels):
        raise ValueError('Cantidad de umbrales incompatible con las etiquetas.')
    out=[]
    for label,active,score,threshold in zip(labels,enabled,scores,thresholds):
        if active and score>=threshold:
            a,p=label.split('|'); out.append({'Aspecto':ASPECTOS[a],'Sentimiento':POL[p],'Puntuación':float(score),'Etiqueta':label})
    return sorted(out,key=lambda x:-x['Puntuación'])

class Motor:
    def __init__(self,folder,name):
        self.folder=Path(folder); self.name=name; self.config=json.loads((self.folder/'config.json').read_text(encoding='utf-8')); c=self.config
        if name not in c['metadata']:
            raise ValueError(f'Modelo no registrado en config.json: {name}')
        self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer=None
        if name=='BETO':
            from transformers import AutoConfig,AutoTokenizer,AutoModelForSequenceClassification
            self.tokenizer=AutoTokenizer.from_pretrained(str(self.folder/'BETO_tokenizer'),local_files_only=True)
            cfg=AutoConfig.from_pretrained(str(self.folder/'BETO_config'),local_files_only=True)
            self.model=AutoModelForSequenceClassification.from_config(cfg)
        else:
            self.model=Recurrent(len(c['vocab']),len(c['labels']),name=='BiLSTM')
        self.model.load_state_dict(torch.load(self.folder/f'{name}.pt',map_location='cpu',weights_only=True),strict=True)
        self.model.to(self.device).eval()
    @torch.inference_mode()
    def analizar(self,textos,batch=8):
        c=self.config; salida=[]
        for start in range(0,len(textos),batch):
            textos_batch=textos[start:start+batch]
            if self.tokenizer:
                x=self.tokenizer(textos_batch,max_length=c['beto_maxlen'],truncation=True,padding='max_length',return_tensors='pt'); z=self.model(**{k:v.to(self.device) for k,v in x.items()}).logits
            else:
                seq=[[c['vocab'].get(t,1) for t in re.findall(r'\w+|[^\w\s]',s.casefold(),flags=re.UNICODE)][:c['maxlen']] or [1] for s in textos_batch]
                lengths=torch.tensor([len(s) for s in seq]); ids=torch.tensor([s+[0]*(c['maxlen']-len(s)) for s in seq],device=self.device); z=self.model(ids,lengths)
            salida.extend(decode(p,c,self.name) for p in z.sigmoid().cpu().tolist())
        return salida
