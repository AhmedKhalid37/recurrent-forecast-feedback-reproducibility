# OpenAI Codex: supplemental CPU checks for the already tagged CUDA engine.
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import ArpackNoConvergence
import torch

from . import engine as e


class TraceGRU(e.ForecastNet):
    def __init__(self):
        super().__init__("GRU",8)
        self.calls=[]
    def forward_inputs(self,inputs,state=None):
        self.calls.append((len(self.calls),inputs.shape[1],inputs.requires_grad,None if state is None else state.requires_grad))
        return super().forward_inputs(inputs,state)


def confirm(path):
    torch.set_num_threads(1)
    e.seed_all(42)
    model=TraceGRU()
    x=torch.randn(3,6,1)
    y=torch.randn(3,5,1)
    e.tbptt_batch(model,x,y,torch.optim.SGD(model.parameters(),lr=.01),4,False,"never",0.,"cpu")
    # The fifth forward call operates at time step 8, the next chunk boundary.
    assert model.calls[4]==(4,1,False,False),model.calls
    assert model.calls[5]==(5,1,True,True),model.calls
    w=sparse.diags([1.8,1.2,.9,.3],format="csr")
    exc=ArpackNoConvergence("forced to exercise fallback",np.array([]),np.empty((4,0)))
    with patch.object(e,"eigs",side_effect=exc):
        first,radius,fallback=e.esn_spectral_rescale(w,.8,42)
        second,radius2,fallback2=e.esn_spectral_rescale(w,.8,42)
    assert fallback and fallback2 and radius==radius2
    np.testing.assert_array_equal(first.toarray(),second.toarray())
    assert abs(max(abs(first.diagonal()))-.8)<1e-10
    output=dict(TBPTT_forward_calls=model.calls,detached_at_chunk_boundary=True,
                seeded_ARPACK_fallback_test=True,fallback_repeated_max_difference=0.)
    path.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    print(json.dumps(confirm(parser.parse_args().output),indent=2))
