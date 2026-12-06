"""Node-only, read-only BF16 views; public base cache keys follow wg.remote_tensor."""
import hashlib
from pathlib import Path
import numpy as np
import wg

CHAINS={'L70':['base','9a2b75','fb32c4','fe289b'],
        'A9':['de732c','9bce30','7bfc48','627607','f4d6b9'],
        'O21':['base','9e85d3','d13727','5ea7dc','397bf0','466465']}
BASE={'O21':('openai/gpt-oss-20b','model-00002-of-00002.safetensors',(201088,2880)),
      'L70':('unsloth/Meta-Llama-3.1-70B-Instruct','model-00001-of-00030.safetensors',(128256,8192))}
ROOT=Path(wg.ROOT)
OUT=ROOT/'results/RowCount'


def matrix(family, stage):
    """Never fetch a new checkpoint; return a memmap of the input embedding only."""
    if stage!='base':
        repo=wg.resolve(stage)
        name,=[n for n in wg.tensor_names(repo) if n.endswith('embed_tokens.weight')]
        dtype,arr=wg.load_raw(repo,name)
        if dtype!='BF16': raise ValueError((repo,name,dtype))
        return arr
    repo,fn,shape=BASE[family]
    key=hashlib.sha1(f'{repo}/{fn}/model.embed_tokens.weight'.encode()).hexdigest()
    path=Path(wg.CACHE)/('rt_'+key)
    if path.stat().st_size!=2*np.prod(shape): raise ValueError(path)
    return np.memmap(path,mode='r',dtype='<u2',shape=shape)
